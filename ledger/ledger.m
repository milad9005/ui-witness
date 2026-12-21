// Motion ledger: loaded into an iOS-simulator app with DYLD_INSERT_LIBRARIES, or built into a copy of a
// development-signed device app (a load command added to its executable; that tooling is not in this release). It needs no
// change to the app's source. It writes one JSON object per line:
//   {"hdr":...}                      once
//   {"decl":...}                     every CAAnimation handed to Core Animation (what was declared)
//   {"f":n,"t":...,"new":[],"ch":{},"gone":[]}   per displayed frame, only the layers whose
//                                    on-screen rect, opacity, scale, order, text or color changed
// Declared animations run in the render server, so their values are read from presentation layers;
// values an app sets itself on every frame show up the same way.
#import <UIKit/UIKit.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <sched.h>
#include <notify.h>
#include <sys/time.h>
#include <objc/message.h>

static FILE *gOut;
static NSMapTable<CALayer *, NSNumber *> *gIds;
static NSMutableDictionary<NSNumber *, NSDictionary *> *gLast;
static int gNextId = 1;
static long gFrame;      // numbers every sample: the main thread's refreshes and, between them, the second thread's
static long gTickFrame;  // the number the main thread's current refresh got (the second thread may have counted on since)
static long gTick;       // the main thread's refreshes alone, for what it schedules by counting them
static BOOL gTicked;
static CFTimeInterval gLinkTime, gLinkTarget;
// The last moment the app was known to be in the background, or to come back from it (CACurrentMediaTime, the display
// link's clock). The display link pauses in the background; the gap it leaves between two refreshes is time away from
// the screen, not a stall, and a gap that holds such a moment is not written as one. (The focus events, `inactive`
// and `active`, are written as before.)
static CFTimeInterval gAwayAt;
static void noteAway(void) { gAwayAt = CACurrentMediaTime(); }

// Non-finite or absurd values (an infinite rect, a degenerate transform) would make the JSON
// writer throw and lose the whole frame, so they are clamped.
static NSNumber *R(double v, double q) {
  if (!isfinite(v)) return @0;
  if (v > 1e7) v = 1e7;
  if (v < -1e7) v = -1e7;
  return @(round(v / q) * q);
}

// On a device the Mac cannot watch the ledger's size cheaply, so every write that is not the once-a-second
// heartbeat posts the Darwin notification `lab.motion.wrote` (at most ten a second), which
// `devicectl device notification observe` sees. On a simulator only with ML_POST_WRITES set.
static void announceWrite(NSDictionary *record) {
  static int posting = -1;
  static _Atomic double last;
  if (posting < 0) posting = !TARGET_OS_SIMULATOR || getenv("ML_POST_WRITES") != NULL;
  if (!posting || record[@"perf"]) return;
  id event = record[@"ev"];
  if ([event isKindOfClass:NSDictionary.class] && [((NSDictionary *)event)[@"kind"] isEqual:@"rate"]) return;
  double now = CACurrentMediaTime();
  if (now - atomic_load(&last) < 0.1) return;
  atomic_store(&last, now);
  notify_post("lab.motion.wrote");
}

static void emit(NSDictionary *record) {
  if (!gOut) return;
  if (![NSJSONSerialization isValidJSONObject:record]) return;
  NSMutableData *json = [[NSJSONSerialization dataWithJSONObject:record options:0 error:nil] mutableCopy];
  if (!json) return;
  [json appendBytes:"\n" length:1];
  @synchronized (gLast) { fwrite(json.bytes, 1, json.length, gOut); }
  announceWrite(record);
}

static NSString *nameOf(CALayer *layer) {
  id delegate = layer.delegate;
  if ([delegate isKindOfClass:UIView.class]) {
    NSString *identifier = ((UIView *)delegate).accessibilityIdentifier;
    return identifier.length ? identifier : NSStringFromClass([delegate class]);
  }
  return NSStringFromClass(layer.class);
}

static NSNumber *idOf(id model, BOOL *isNew) {
  NSNumber *known = [gIds objectForKey:model];
  if (isNew) *isNew = known == nil;
  if (known) return known;
  NSNumber *fresh = @(gNextId++);
  [gIds setObject:fresh forKey:model];
  return fresh;
}

static NSString *hexColor(CGColorRef color);
static id jsonValue(id value) {
  if (!value) return NSNull.null;
  if (CFGetTypeID((__bridge CFTypeRef)value) == CGColorGetTypeID()) return hexColor((__bridge CGColorRef)value);
  if ([value isKindOfClass:NSNumber.class]) return R([value doubleValue], 0.001);
  if ([value isKindOfClass:NSValue.class]) {
    const char *type = [value objCType];
    if (!strcmp(type, @encode(CGPoint))) { CGPoint p = [value CGPointValue]; return @[R(p.x, .01), R(p.y, .01)]; }
    if (!strcmp(type, @encode(CGSize))) { CGSize s = [value CGSizeValue]; return @[R(s.width, .01), R(s.height, .01)]; }
    if (!strcmp(type, @encode(CGRect))) { CGRect r = [value CGRectValue]; return @[R(r.origin.x, .01), R(r.origin.y, .01), R(r.size.width, .01), R(r.size.height, .01)]; }
    if (!strcmp(type, @encode(CATransform3D))) {
      CATransform3D m = [value CATransform3DValue];
      // A turn out of the screen's plane (a card flip) is not an in-plane rotation: name its axis.
      if (fabs(m.m13) > 1e-4 || fabs(m.m31) > 1e-4 || fabs(m.m23) > 1e-4 || fabs(m.m32) > 1e-4 || m.m33 < 0.9999) {
        BOOL upright = fabs(m.m12) < 1e-4 && fabs(m.m21) < 1e-4;
        BOOL aboutY = upright && fabs(m.m22 - 1) < 1e-3, aboutX = upright && fabs(m.m11 - 1) < 1e-3;
        double angle = (aboutY ? atan2(m.m31, m.m33) : aboutX ? atan2(m.m23, m.m22) : 0) * 180 / M_PI;
        return @{@"axis": aboutY ? @"y" : aboutX ? @"x" : @"3d", @"turn3": R(angle, .1), @"rot": @0,
                 @"sx": R(sqrt(m.m11 * m.m11 + m.m12 * m.m12 + m.m13 * m.m13), .001),
                 @"sy": R(sqrt(m.m21 * m.m21 + m.m22 * m.m22 + m.m23 * m.m23), .001), @"tx": R(m.m41, .01), @"ty": R(m.m42, .01)};
      }
      double turn = atan2(m.m12, m.m11) * 180 / M_PI;
      return @{@"sx": R(hypot(m.m11, m.m12), .001), @"sy": R(hypot(m.m21, m.m22), .001), @"rot": R(turn, .1), @"tx": R(m.m41, .01), @"ty": R(m.m42, .01)};
    }
  }
  return [[value description] substringToIndex:MIN((NSUInteger)60, [value description].length)];
}

static void describe(CAAnimation *animation, NSMutableDictionary *out) {
  out[@"cls"] = NSStringFromClass(animation.class);
  out[@"dur"] = R(animation.duration, .001);
  out[@"begin"] = R(animation.beginTime, .0001);
  if (animation.speed != 1) out[@"speed"] = @(animation.speed);
  // An endless animation has an infinite count, which JSON cannot hold: -1 stands for "forever".
  if (animation.repeatCount) out[@"repeat"] = isfinite(animation.repeatCount) && animation.repeatCount < 1e6 ? @(animation.repeatCount) : @(-1);
  if ([animation isKindOfClass:CATransition.class]) out[@"transition"] = ((CATransition *)animation).type ?: @"fade";
  CAMediaTimingFunction *timing = animation.timingFunction;
  if (timing) {
    float a[2], b[2];
    [timing getControlPointAtIndex:1 values:a];
    [timing getControlPointAtIndex:2 values:b];
    out[@"bezier"] = @[R(a[0], .001), R(a[1], .001), R(b[0], .001), R(b[1], .001)];
  }
  if ([animation isKindOfClass:CAPropertyAnimation.class]) {
    CAPropertyAnimation *property = (CAPropertyAnimation *)animation;
    out[@"key"] = property.keyPath ?: @"";
    if (property.additive) out[@"additive"] = @YES;
  }
  if ([animation isKindOfClass:CABasicAnimation.class]) {
    CABasicAnimation *basic = (CABasicAnimation *)animation;
    if (basic.fromValue) out[@"from"] = jsonValue(basic.fromValue);
    if (basic.toValue) out[@"to"] = jsonValue(basic.toValue);
    if (basic.byValue) out[@"by"] = jsonValue(basic.byValue);
  }
  if ([animation isKindOfClass:CASpringAnimation.class]) {
    CASpringAnimation *spring = (CASpringAnimation *)animation;
    out[@"spring"] = @{@"mass": R(spring.mass, .001), @"stiffness": R(spring.stiffness, .01), @"damping": R(spring.damping, .01),
                       @"v0": R(spring.initialVelocity, .001), @"settle": R(spring.settlingDuration, .001)};
  }
  if ([animation isKindOfClass:CAKeyframeAnimation.class]) {
    CAKeyframeAnimation *keyframes = (CAKeyframeAnimation *)animation;
    out[@"keyframes"] = @(keyframes.values.count);
  }
  if ([animation isKindOfClass:CAAnimationGroup.class]) {
    NSMutableArray *children = [NSMutableArray new];
    for (CAAnimation *child in ((CAAnimationGroup *)animation).animations) {
      NSMutableDictionary *entry = [NSMutableDictionary new];
      describe(child, entry);
      [children addObject:entry];
    }
    out[@"group"] = children;
  }
}

static const void *kDisplayCount = &kDisplayCount;
static const void *kKnownName = &kKnownName;
static void (*gOriginalDisplay)(id, SEL);
static void ledgerDisplay(CALayer *self, SEL command) {
  NSNumber *count = objc_getAssociatedObject(self, kDisplayCount);
  objc_setAssociatedObject(self, kDisplayCount, @(count.intValue + 1), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  gOriginalDisplay(self, command);
}

// ---- Sampling while the main thread is blocked. An animation handed to the system goes on while
// the app's main thread is busy; the recorder's own walk cannot run then. A second thread watches
// for that: when the main thread has missed refreshes, it reads the presentation of the layers that
// have such animations (and of what they hold) and writes those samples, marked `off`.
//
// No hook ever holds a lock while it calls into UIKit or Core Animation, and none can wait on itself
// (a run once aborted the app under test: the main thread held a lock across its walk, the walk asked
// SwiftUI for its accessibility elements, SwiftUI built a refresh control whose set-up animation came
// back into the addAnimation hook, and the hook took the same lock again). Instead:
// - the main thread says it is reading or numbering layers with a count only it changes (re-entry just
//   counts deeper) and a flag the second thread reads; before going on it waits only for a read the
//   second thread has already begun, and that read never waits on the main thread;
// - the second thread takes Core Animation's transaction lock first, then raises its own flag, and
//   steps aside at once when the main thread is busy;
// - an animation added while the recorder itself is running on that thread (from its walk, its own
//   reads or a declaration) is passed through at once and declared after the recorder has finished.
static _Atomic int gMainBusy;          // set while the main thread reads or numbers layers
static _Atomic int gOffBusy;           // set while the second thread reads layers
static int gMainDepth;                 // the main thread's own nesting of the above (main thread only)
static __thread int tInRecorder;       // this thread is inside recorder code (a hook's own work, the walk)
static void mainEnter(void) {
  if (gMainDepth++ > 0) return;
  atomic_store(&gMainBusy, 1);
  while (atomic_load(&gOffBusy)) sched_yield();
}
static void mainLeave(void) {
  if (--gMainDepth == 0) atomic_store(&gMainBusy, 0);
}
static NSHashTable<CALayer *> *gAnimated;                // model layers with an animation handed to the system
static CFTimeInterval gMainTickWall;                     // when the main thread last answered a refresh
static NSMutableDictionary<NSNumber *, NSDictionary *> *gOffLast;  // what the second thread last wrote, per layer
// What a layer says of itself is what the screen shows only once the main thread has finished the
// turn in which it changed the layer: until then the layers already hold values that have not been
// handed to the system (a strict review found tapes telling such values as observed). So the second
// thread samples only while nothing was handed over since the main thread last finished a turn, and
// only layers whose own values are those the main thread left there at that moment.
static CFTimeInterval gLastHandOver;   // when the app last handed an animation to the system
static CFTimeInterval gLastFinished;   // when the main thread last finished a turn (after Core Animation's commit)
static NSMapTable<CALayer *, NSNumber *> *gModelMarks;  // what each layer under an animation said of itself then

static uint64_t modelMark(CALayer *model) {
  CGPoint position = model.position, anchor = model.anchorPoint;
  CGRect bounds = model.bounds;
  CATransform3D transform = model.transform;
  double values[] = {position.x, position.y, anchor.x, anchor.y, bounds.origin.x, bounds.origin.y, bounds.size.width, bounds.size.height,
                     model.opacity, model.hidden ? 1 : 0, transform.m11, transform.m12, transform.m21, transform.m22, transform.m41, transform.m42};
  uint64_t mark = 1469598103934665603ULL;
  for (size_t index = 0; index < sizeof(values) / sizeof(values[0]); index++) {
    uint64_t bits;
    memcpy(&bits, &values[index], sizeof(bits));
    mark = (mark ^ bits) * 1099511628211ULL;
  }
  return mark;
}

static void markModels(CALayer *model, int *budget, int depth) {
  if (!model || depth > 40 || *budget <= 0) return;
  (*budget)--;
  [gModelMarks setObject:@(modelMark(model)) forKey:model];
  for (CALayer *child in model.sublayers) markModels(child, budget, depth + 1);
}

static void (*gOriginalAdd)(id, SEL, CAAnimation *, NSString *);
static void declare(CALayer *layer, CAAnimation *animation, NSString *key, CFTimeInterval at) {
  tInRecorder++;
  @try {
    NSMutableDictionary *declared = [NSMutableDictionary new];
    describe(animation, declared);
    // (only the recorder's own tables while the second thread is held off: no UIKit, no Core Animation)
    mainEnter();
    declared[@"layer"] = idOf(layer, NULL);
    if (!gAnimated) gAnimated = [NSHashTable weakObjectsHashTable];
    [gAnimated addObject:layer];
    gLastHandOver = CACurrentMediaTime();
    mainLeave();
    declared[@"name"] = nameOf(layer);
    declared[@"animKey"] = key ?: @"";
    // An animation on a mask belongs to the layer it masks: the mask itself is not in the tree.
    CALayer *owner = layer.superlayer;
    if (owner && owner.mask == layer) {
      mainEnter();
      declared[@"maskOf"] = idOf(owner, NULL);
      mainLeave();
    }
    declared[@"at"] = R(at, .0001);
    // Declared on something that cannot be seen (inside a hidden or fully transparent layer): it will
    // run without showing, which a reader of the tape must be told.
    // Both the resting state (the model) and what is on the screen at this moment (the presentation)
    // must say so: something being sent away already has its resting state out of sight while it
    // is still in full view.
    CALayer *top = layer;
    for (CALayer *above = layer.superlayer; above; above = above.superlayer) {
      top = above;
      CALayer *shown = above.presentationLayer;
      if ((above.hidden || above.opacity <= 0.01) && (!shown || shown.hidden || shown.opacity <= 0.01)) { declared[@"hid"] = @1; break; }
    }
    // (or wholly outside its window, like a refresh control resting above the content)
    if (!declared[@"hid"] && top != layer && !CGRectIsEmpty(layer.bounds) && !CGRectIntersectsRect([layer convertRect:layer.bounds toLayer:top], top.bounds)) {
      CALayer *shown = layer.presentationLayer, *shownTop = top.presentationLayer;
      if (!shown || !shownTop || !CGRectIntersectsRect([shown convertRect:shown.bounds toLayer:shownTop], shownTop.bounds)) declared[@"hid"] = @1;
    }
    NSString *keyPath = declared[@"key"];
    if (keyPath.length) declared[@"model"] = jsonValue([layer valueForKeyPath:keyPath]);
    emit(@{@"decl": declared});
    // A declaration can be the only record of a change (an image cross-dissolve), so it must not wait in the buffer.
    if (gOut) fflush(gOut);
  } @catch (__unused id error) {}
  tInRecorder--;
}

// Animations added while the recorder was running on the main thread, declared once it has finished.
static NSMutableArray<NSArray *> *gDeferred;
static void declareDeferred(void) {
  if (tInRecorder || gMainDepth || !gDeferred.count) return;
  // (bounded: declarations that themselves cause animations cannot keep this going)
  for (int round = 0; round < 256 && gDeferred.count; round++) {
    NSArray *entry = gDeferred.firstObject;
    [gDeferred removeObjectAtIndex:0];
    declare(entry[0], entry[1], entry[2], [entry[3] doubleValue]);
  }
  [gDeferred removeAllObjects];
}

static void ledgerAddAnimation(CALayer *self, SEL command, CAAnimation *animation, NSString *key) {
  // Layers are named and numbered on the main thread only; animations added elsewhere are passed through.
  if (NSThread.isMainThread && animation) {
    if (tInRecorder || gMainDepth) {
      // Added from inside the recorder's own work (its walk, a declaration): nothing is read and no
      // table is touched here; the animation goes on at once and is declared when the recorder has finished.
      @try {
        if (!gDeferred) gDeferred = [NSMutableArray new];
        if (gDeferred.count < 256) [gDeferred addObject:@[self, [animation copy], key ?: @"", @(CACurrentMediaTime())]];
      } @catch (__unused id error) {}
      gOriginalAdd(self, command, animation, key);
      return;
    }
    declare(self, animation, key, CACurrentMediaTime());
    gOriginalAdd(self, command, animation, key);
    declareDeferred();
    return;
  }
  gOriginalAdd(self, command, animation, key);
}

static NSString *hexColor(CGColorRef color) {
  if (!color) return @"";
  size_t count = CGColorGetNumberOfComponents(color);
  const CGFloat *c = CGColorGetComponents(color);
  // A translucent color keeps its alpha as a fourth pair, so it is not mistaken for an opaque one.
  CGFloat alpha = CGColorGetAlpha(color);
  NSString *suffix = alpha < 0.995 ? [NSString stringWithFormat:@"%02x", (int)lround(alpha * 255)] : @"";
  if (count >= 3) return [NSString stringWithFormat:@"%02x%02x%02x%@", (int)lround(c[0] * 255), (int)lround(c[1] * 255), (int)lround(c[2] * 255), suffix];
  if (count >= 1) { int g = (int)lround(c[0] * 255); return [NSString stringWithFormat:@"%02x%02x%02x%@", g, g, g, suffix]; }
  return @"";
}

// A password's text never reaches the ledger. The secure text field a view belongs to, itself or one of the few views
// above it (the field editor and the label inside a UITextField with secureTextEntry: a SwiftUI SecureField and a React
// Native secure TextInput are such a field), or nil.
static UITextField *secureFieldOf(id view) {
  if (![view isKindOfClass:UIView.class]) return nil;
  UIView *at = view;
  for (int depth = 0; at && depth < 6; depth++, at = at.superview) {
    if ([at isKindOfClass:UITextField.class] && ((UITextField *)at).secureTextEntry) return (UITextField *)at;
  }
  return nil;
}

// What the ledger says of a secret text: a bullet per character, as the screen shows it, at most 16 (the same as the
// Android recorder's): that something was typed and roughly how much, never what.
static NSString *maskedText(NSString *text) {
  NSUInteger count = MIN((NSUInteger)16, [text lengthOfBytesUsingEncoding:NSUTF32StringEncoding] / 4);
  return [@"" stringByPaddingToLength:count withString:@"\u2022" startingAtIndex:0];
}

// The text a view shows, whichever class draws it: UIKit labels and fields, React Native paragraphs.
// (Inside a secure field that holds a text: bullets. An empty secure field shows its placeholder, which is no secret.)
static NSString *textOf(id view) {
  NSString *text = nil;
  @try {
    if ([view isKindOfClass:UILabel.class]) text = ((UILabel *)view).text;
    else if ([view isKindOfClass:UITextField.class]) text = ((UITextField *)view).text;
    else if ([view isKindOfClass:UITextView.class]) text = ((UITextView *)view).text;
    else if ([view respondsToSelector:@selector(attributedText)]) text = [[view performSelector:@selector(attributedText)] string];
  } @catch (__unused id error) {}
  if (!text) return nil;
  UITextField *secure = secureFieldOf(view);
  if (secure) {
    NSString *typed = secure.text;
    if (typed.length) return maskedText(typed);
  }
  return text.length > 80 ? [[text substringToIndex:80] stringByAppendingString:@"..."] : text;
}

// Identifies the bitmap a layer shows, so an image swap is seen even when nothing moves.
// How a text is set: its size and weight, its colour, and the runs of it that are set otherwise (a
// word in bold, a coloured span). What a screenshot shows of a text beyond its words.
static NSString *weightName(UIFont *font) {
  NSDictionary *traits = [font.fontDescriptor objectForKey:UIFontDescriptorTraitsAttribute];
  double weight = [traits[UIFontWeightTrait] doubleValue];
  BOOL italic = (font.fontDescriptor.symbolicTraits & UIFontDescriptorTraitItalic) != 0;
  NSString *name = weight <= -0.5 ? @"thin" : weight <= -0.2 ? @"light" : weight < 0.2 ? @"regular" : weight < 0.3 ? @"medium"
                 : weight < 0.45 ? @"semibold" : weight < 0.6 ? @"bold" : @"heavy";
  return italic ? [name stringByAppendingString:@" italic"] : name;
}

static NSDictionary *styleOf(id view) {
  @try {
    NSAttributedString *text = nil;
    if ([view respondsToSelector:@selector(attributedText)]) text = [view performSelector:@selector(attributedText)];
    if (![text isKindOfClass:NSAttributedString.class] || !text.length) return nil;
    NSMutableArray<NSDictionary *> *runs = [NSMutableArray new];
    [text enumerateAttributesInRange:NSMakeRange(0, MIN(text.length, (NSUInteger)200)) options:0 usingBlock:^(NSDictionary *attributes, NSRange range, BOOL *stop) {
      UIFont *font = attributes[NSFontAttributeName];
      UIColor *colour = attributes[NSForegroundColorAttributeName];
      if (!font && [view respondsToSelector:@selector(font)]) font = [view performSelector:@selector(font)];
      if (!colour && [view respondsToSelector:@selector(textColor)]) colour = [view performSelector:@selector(textColor)];
      NSString *look = [NSString stringWithFormat:@"%@ %@", font ? [NSString stringWithFormat:@"%g", round(font.pointSize * 10) / 10] : @"?", font ? weightName(font) : @"?"];
      NSString *ink = colour ? hexColor(colour.CGColor) : @"";
      NSDictionary *last = runs.lastObject;
      if (last && [last[@"f"] isEqual:look] && [last[@"tc"] isEqual:ink]) {
        runs[runs.count - 1] = @{@"t": [last[@"t"] stringByAppendingString:[text.string substringWithRange:range]], @"f": look, @"tc": ink};
      } else {
        runs[runs.count] = @{@"t": [text.string substringWithRange:range], @"f": look, @"tc": ink};
      }
    }];
    if (!runs.count) return nil;
    // the look of most of the text, and the runs that differ from it
    NSMutableDictionary<NSString *, NSNumber *> *weights = [NSMutableDictionary new];
    for (NSDictionary *run in runs) {
      NSString *keyed = [NSString stringWithFormat:@"%@|%@", run[@"f"], run[@"tc"]];
      weights[keyed] = @(weights[keyed].integerValue + [run[@"t"] length]);
    }
    NSString *main = [weights keysSortedByValueUsingComparator:^NSComparisonResult(NSNumber *a, NSNumber *b) { return [b compare:a]; }].firstObject;
    NSArray *parts = [main componentsSeparatedByString:@"|"];
    NSMutableDictionary *style = [@{@"font": parts[0]} mutableCopy];
    if ([parts[1] length]) style[@"tc"] = parts[1];
    if (runs.count > 1) {
      NSMutableArray *spans = [NSMutableArray new];
      for (NSDictionary *run in runs) {
        if (spans.count >= 6) break;
        NSString *t = run[@"t"];
        [spans addObject:@{@"t": t.length > 30 ? [t substringToIndex:30] : t, @"f": run[@"f"], @"tc": run[@"tc"]}];
      }
      style[@"spans"] = spans;
    }
    return style;
  } @catch (__unused id error) { return nil; }
}

static NSString *imageOf(CALayer *model) {
  id contents = model.contents;
  if (!contents || CFGetTypeID((__bridge CFTypeRef)contents) != CGImageGetTypeID()) return nil;
  CGImageRef image = (__bridge CGImageRef)contents;
  // A bitmap stretched from its middle (shadows, rounded borders, bar backgrounds) is decoration, not a picture.
  if (!CGRectEqualToRect(model.contentsCenter, CGRectMake(0, 0, 1, 1))) return nil;
  return [NSString stringWithFormat:@"%zux%zu#%04lx", CGImageGetWidth(image), CGImageGetHeight(image), ((uintptr_t)image >> 4) & 0xffff];
}

// A border drawn as a bitmap stretched from its middle (React Native draws a view's border this way when
// it cannot use the layer's own: a border on some sides only, like a row's divider, or a border that
// must sit behind the content): read its colour, width, sides and corner from the bitmap's edges.
static const void *kBorderImage = &kBorderImage;
static const void *kBorderOf = &kBorderOf;
static NSDictionary *borderImageOf(CALayer *model) {
  id contents = model.contents;
  if (!contents || CFGetTypeID((__bridge CFTypeRef)contents) != CGImageGetTypeID()) return nil;
  if (CGRectEqualToRect(model.contentsCenter, CGRectMake(0, 0, 1, 1))) return nil;
  CGImageRef image = (__bridge CGImageRef)contents;
  if (objc_getAssociatedObject(model, kBorderImage) == contents) {
    id known = objc_getAssociatedObject(model, kBorderOf);
    return known == NSNull.null ? nil : known;
  }
  NSDictionary *found = nil;
  size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
  if (w >= 1 && h >= 1 && w <= 1024 && h <= 1024) {
    uint8_t *px = calloc(w * h, 4);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef context = CGBitmapContextCreate(px, w, h, 8, w * 4, space, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(space);
    if (context) {
      CGContextDrawImage(context, CGRectMake(0, 0, w, h), image);
      CGContextRelease(context);
      double scale = model.contentsScale > 0 ? model.contentsScale : 1;
      // (rows in memory run from the top of the picture)
      uint8_t *(^at)(size_t, size_t) = ^uint8_t *(size_t x, size_t y) { return px + (y * w + x) * 4; };
      // the stretched middle (what fills the inside of the box) is where the picture's centre is
      CGRect middle = model.contentsCenter;
      size_t mx = MIN(w - 1, (size_t)floor((middle.origin.x + middle.size.width / 2) * w));
      size_t my = MIN(h - 1, (size_t)floor((middle.origin.y + middle.size.height / 2) * h));
      if (at(mx, my)[3] < 16) {
        // each side: how far its line runs in from the edge, along the middle's row or column
        size_t runs[4] = {0, 0, 0, 0};
        uint8_t *edges[4] = {at(mx, 0), at(w - 1, my), at(mx, h - 1), at(0, my)};
        for (size_t k = 0; k < my && at(mx, k)[3] >= 128; k++) runs[0]++;
        for (size_t k = 0; k + 1 + mx < w && at(w - 1 - k, my)[3] >= 128; k++) runs[1]++;
        for (size_t k = 0; k + 1 + my < h && at(mx, h - 1 - k)[3] >= 128; k++) runs[2]++;
        for (size_t k = 0; k < mx && at(k, my)[3] >= 128; k++) runs[3]++;
        NSArray *names = @[@"top", @"right", @"bottom", @"left"];
        NSMutableArray *sides = [NSMutableArray new];
        int first = -1;
        for (int k = 0; k < 4; k++) if (runs[k]) { [sides addObject:names[k]]; if (first < 0) first = k; }
        if (first >= 0) {
          uint8_t *edge = edges[first];
          double alpha = edge[3] / 255.0;
          NSString *colour = [NSString stringWithFormat:@"%02x%02x%02x", (int)lround(edge[0] / alpha), (int)lround(edge[1] / alpha), (int)lround(edge[2] / alpha)];
          NSMutableDictionary *border = [@{@"bc": colour, @"bw": R(runs[first] / scale, .1)} mutableCopy];
          if (sides.count < 4) border[@"bs"] = [sides componentsJoinedByString:@" "];
          // a rounded corner leaves the top row's first pixels open
          if (runs[0] && runs[3]) {
            size_t open = 0;
            while (open < mx && at(open, 0)[3] < 128) open++;
            // (the outer edge of a corner of radius r, crossed by the top row of pixels at height y, starts at x
            // where (r - x)^2 + (r - y)^2 = r^2)
            double x = open / scale, y = 0.5 / scale;
            if (x > 0.5) border[@"rad"] = R(x + y + sqrt(2 * x * y), .1);
          }
          found = border;
        }
      }
    }
    free(px);
  }
  objc_setAssociatedObject(model, kBorderImage, contents, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  objc_setAssociatedObject(model, kBorderOf, found ?: NSNull.null, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  return found;
}

// Pixels the recorder cannot describe from the layer tree: the tape must say so and attach a crop.
static NSString *surfaceOf(CALayer *model, id delegate, BOOL described) {
  static Class metal, gl, player, sample;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    metal = NSClassFromString(@"CAMetalLayer"); gl = NSClassFromString(@"CAEAGLLayer");
    player = NSClassFromString(@"AVPlayerLayer"); sample = NSClassFromString(@"AVSampleBufferDisplayLayer");
  });
  if ((metal && [model isKindOfClass:metal]) || (gl && [model isKindOfClass:gl])) return @"metal";
  if ((player && [model isKindOfClass:player]) || (sample && [model isKindOfClass:sample])) return @"video";
  if (![delegate isKindOfClass:UIView.class]) return nil;
  NSString *name = NSStringFromClass([delegate class]);
  if ([name isEqualToString:@"WKWebView"]) return @"web";
  // UIKit transitions show a bitmap copy of a screen instead of the screen itself.
  if ([name containsString:@"ReplicantView"] || [name containsString:@"PortalView"]) return @"snapshot";
  if (textOf(((UIView *)delegate).superview)) return nil;  // the drawing half of a text component
  // A view of the app's own that overrides drawRect: paints whatever it likes.
  if (!described && model.contents && ![name hasPrefix:@"UI"] && ![name hasPrefix:@"_UI"]
      && [delegate methodForSelector:@selector(drawRect:)] != [UIView instanceMethodForSelector:@selector(drawRect:)]) return @"drawn";
  return nil;
}

// A shape layer is often left without bounds: what it paints is then where its path is.
static CGRect extentOf(CALayer *layer) {
  CGRect bounds = layer.bounds;
  if (!CGRectIsEmpty(bounds) || ![layer isKindOfClass:CAShapeLayer.class]) return bounds;
  CAShapeLayer *shape = (CAShapeLayer *)layer;
  if (!shape.path) return bounds;
  CGRect box = CGPathGetBoundingBox(shape.path);
  if (CGRectIsNull(box) || CGRectIsEmpty(box)) return bounds;
  CGFloat edge = shape.strokeColor && shape.lineWidth > 0 ? shape.lineWidth / 2 : 0;
  return CGRectInset(box, -edge, -edge);
}

// ---- SwiftUI. A hosting view draws its texts into layers that hold only pixels; what they say
// is in its accessibility tree (the counterpart of the semantic tree read for Jetpack Compose).
// The tree is read when the screen has just changed, at most as often as its own cost allows,
// and its elements are written as children of the hosting view's layer. Their frames come from
// the model, so an element follows its hosting view when that is animated as a whole; motion
// inside the hosting view is in the layers, not here.
static BOOL gChangedLastFrame, gAccessibilityOn;
static long gLastChangeFrame;
static double gTreeCostMs = 1;       // what reading every SwiftUI tree of one frame cost, smoothed
static double gTreeCostTotalMs = 0;  // the same, summed over the frame being sampled
static NSMutableDictionary<NSNumber *, NSArray<NSDictionary *> *> *gTrees;      // hosting layer id -> what was read last
static NSMutableDictionary<NSNumber *, NSNumber *> *gTreeReadAt;                // hosting layer id -> frame of that read
static NSMutableDictionary<NSNumber *, NSMutableDictionary<NSString *, NSNumber *> *> *gTreeKeys;  // to keep ids when nodes are rebuilt

static void enableAccessibility(void) {
  if (getenv("ML_NO_AX")) return;
  // What KIF and XCUITest do: without it SwiftUI builds no accessibility tree in a plain run.
  void *library = dlopen("/usr/lib/libAccessibility.dylib", RTLD_LAZY);
  if (!library) return;
  void (*application)(int) = (void (*)(int))dlsym(library, "_AXSApplicationAccessibilitySetEnabled");
  void (*automation)(int) = (void (*)(int))dlsym(library, "_AXSSetAutomationEnabled");
  if (application) application(1);
  if (automation) automation(1);
  gAccessibilityOn = application != NULL || automation != NULL;
}

static void collectAccessible(id element, NSMutableArray<NSDictionary *> *out, int depth, int *budget, NSInteger parent) {
  if (!element || depth > 24 || *budget <= 0) return;
  @try {
    NSArray *children = nil;
    if ([element respondsToSelector:@selector(accessibilityElements)]) children = [element accessibilityElements];
    if (!children && [element respondsToSelector:@selector(accessibilityElementCount)]) {
      NSInteger count = [element accessibilityElementCount];
      if (count > 0 && count != NSNotFound && count < 2000) {
        NSMutableArray *found = [NSMutableArray new];
        for (NSInteger index = 0; index < count; index++) {
          id child = [element accessibilityElementAtIndex:index];
          if (child) [found addObject:child];
        }
        children = found;
      }
    }
    for (id child in children) {
      if ((*budget)-- <= 0) return;
      // Views inside SwiftUI are walked as layers; those SwiftUI made itself are read from there in turn.
      if ([child isKindOfClass:UIView.class]) continue;
      NSString *label = [child respondsToSelector:@selector(accessibilityLabel)] ? [child accessibilityLabel] : nil;
      NSString *value = [child respondsToSelector:@selector(accessibilityValue)] ? [child accessibilityValue] : nil;
      NSString *identifier = [child respondsToSelector:@selector(accessibilityIdentifier)] ? [child accessibilityIdentifier] : nil;
      UIAccessibilityTraits traits = [child respondsToSelector:@selector(accessibilityTraits)] ? [child accessibilityTraits] : 0;
      CGRect frame = [child respondsToSelector:@selector(accessibilityFrame)] ? [child accessibilityFrame] : CGRectZero;
      if (![label isKindOfClass:NSString.class]) label = nil;
      if (![value isKindOfClass:NSString.class]) value = nil;
      if (![identifier isKindOfClass:NSString.class]) identifier = nil;
      BOOL toggle = (traits & UIAccessibilityTraitToggleButton) != 0 && ([value isEqualToString:@"1"] || [value isEqualToString:@"0"]);
      NSString *text = label.length ? (value.length && !toggle ? [NSString stringWithFormat:@"%@: %@", label, value] : label) : (toggle ? nil : value);
      NSInteger own = parent;
      if ((text.length || identifier.length || (traits & UIAccessibilityTraitImage)) && frame.size.width > 0 && frame.size.height > 0
          && isfinite(frame.origin.x) && isfinite(frame.origin.y)) {
        NSMutableArray<NSString *> *flags = [NSMutableArray new];
        if (traits & UIAccessibilityTraitSelected) [flags addObject:@"selected"];
        if (toggle) [flags addObject:[value isEqualToString:@"1"] ? @"checked" : @"unchecked"];
        if (traits & UIAccessibilityTraitNotEnabled) [flags addObject:@"disabled"];
        own = (NSInteger)out.count;
        [out addObject:@{@"node": child, @"txt": text.length > 80 ? [[text substringToIndex:80] stringByAppendingString:@"..."] : (text ?: @""),
                         @"name": identifier.length ? identifier : (text.length ? @"Text" : @"Image"),
                         @"frame": [NSValue valueWithCGRect:frame], @"st": [flags componentsJoinedByString:@" "],
                         @"image": @((traits & UIAccessibilityTraitImage) != 0), @"depth": @(depth), @"parent": @(parent)}];
      }
      collectAccessible(child, out, depth + 1, budget, own);
    }
  } @catch (__unused id error) {}
}

static void walkAccessible(UIView *hosting, NSNumber *hostId, CGRect hostRect, CGRect clip, double alpha, int depth,
                           NSMutableDictionary *changes, NSMutableArray *added, NSMutableSet *seen) {
  if (!gAccessibilityOn || !hosting.window) return;
  if (!gTrees) { gTrees = [NSMutableDictionary new]; gTreeReadAt = [NSMutableDictionary new]; gTreeKeys = [NSMutableDictionary new]; }
  NSArray<NSDictionary *> *tree = gTrees[hostId];
  long readAt = gTreeReadAt[hostId] ? gTreeReadAt[hostId].longValue : -1000;
  long every = MAX(1, MIN(12, (long)ceil(gTreeCostMs / 2.0)));
  // Read again when the screen changed in the last frame (not more often than the read's own
  // cost allows), and once more when it has just come to rest, so that the settled state is exact.
  BOOL settled = !gChangedLastFrame && gTick - gLastChangeFrame == 6 && readAt < gLastChangeFrame + 6;
  if (!tree || settled || (gChangedLastFrame && gTick - readAt >= every)) {
    CFTimeInterval began = CACurrentMediaTime();
    NSMutableArray<NSDictionary *> *found = [NSMutableArray new];
    int budget = 800;
    collectAccessible(hosting, found, 0, &budget, -1);
    // The frames are the model's, in screen coordinates: keep each as its place within the host,
    // so that between two reads the nodes ride with the host wherever it is presented.
    CGRect model = [hosting convertRect:hosting.bounds toView:nil];
    NSMutableArray<NSDictionary *> *placed = [NSMutableArray arrayWithCapacity:found.count];
    for (NSDictionary *entry in found) {
      CGRect frame = [hosting.window convertRect:[entry[@"frame"] CGRectValue] fromWindow:nil];
      NSMutableDictionary *kept = [entry mutableCopy];
      kept[@"frame"] = [NSValue valueWithCGRect:CGRectOffset(frame, -model.origin.x, -model.origin.y)];
      [placed addObject:kept];
    }
    gTreeCostTotalMs += (CACurrentMediaTime() - began) * 1000;
    gTrees[hostId] = tree = placed;
    gTreeReadAt[hostId] = @(gTick);
  }
  if (!tree.count) return;
  NSMutableDictionary<NSString *, NSNumber *> *previousKeys = gTreeKeys[hostId] ?: [NSMutableDictionary new];
  NSMutableDictionary<NSString *, NSNumber *> *keys = [NSMutableDictionary new];
  NSMutableArray<NSNumber *> *ids = [NSMutableArray arrayWithCapacity:tree.count];
  int order = 1000;
  for (NSDictionary *entry in tree) {
    id node = entry[@"node"];
    CGRect frame = [entry[@"frame"] CGRectValue];
    NSString *key = [NSString stringWithFormat:@"%@|%@|%.0f,%.0f,%.0f,%.0f", entry[@"name"], entry[@"txt"],
                     frame.origin.x, frame.origin.y, frame.size.width, frame.size.height];
    NSNumber *identifier = [gIds objectForKey:node];
    BOOL isNew = NO;
    if (!identifier) {
      // SwiftUI may hand out fresh node objects for what is the same element: recognise it by what it says and where it sits.
      identifier = previousKeys[key] ?: @(gNextId++);
      isNew = gLast[identifier] == nil;
      [gIds setObject:identifier forKey:node];
    }
    if (keys[key] && ![keys[key] isEqual:identifier]) key = [key stringByAppendingFormat:@"#%@", identifier];
    keys[key] = identifier;
    [ids addObject:identifier];
    NSInteger above = [entry[@"parent"] integerValue];
    NSNumber *parent = above >= 0 && above < (NSInteger)ids.count - 1 ? ids[above] : hostId;
    frame = CGRectOffset(frame, hostRect.origin.x, hostRect.origin.y);
    CGRect shown = CGRectIntersection(frame, clip);
    double area = frame.size.width * frame.size.height;
    double visible = area > 0 && !CGRectIsNull(shown) ? shown.size.width * shown.size.height / area : (area > 0 ? 0 : 1);
    NSMutableDictionary *state = [@{
      @"x": R(frame.origin.x, .1), @"y": R(frame.origin.y, .1), @"w": R(frame.size.width, .1), @"h": R(frame.size.height, .1),
      @"a": R(alpha, .001), @"s": @1, @"o": @(order++), @"bg": @"", @"v": R(visible, .01), @"p": parent, @"name": entry[@"name"],
    } mutableCopy];
    if ([entry[@"txt"] length]) state[@"txt"] = entry[@"txt"];
    if ([entry[@"st"] length]) state[@"st"] = entry[@"st"];
    // a picture known only by its place: its own pixel size is not reachable, the box on screen is given
    if ([entry[@"image"] boolValue]) state[@"img"] = [NSString stringWithFormat:@"%.0fx%.0f#~%@", frame.size.width * UIScreen.mainScreen.scale,
                                                      frame.size.height * UIScreen.mainScreen.scale, identifier];
    [seen addObject:identifier];
    NSDictionary *previous = gLast[identifier];
    if (isNew || !previous) {
      NSMutableDictionary *record = [state mutableCopy];
      record[@"id"] = identifier;
      record[@"depth"] = @(depth + 1 + [entry[@"depth"] intValue]);
      record[@"parent"] = parent;
      [added addObject:record];
    } else {
      NSMutableDictionary *delta = nil;
      for (NSString *field in previous) if (!state[field]) { if (!delta) delta = [NSMutableDictionary new]; delta[field] = NSNull.null; }
      for (NSString *field in state) if (![state[field] isEqual:previous[field]]) { if (!delta) delta = [NSMutableDictionary new]; delta[field] = state[field]; }
      if (delta) changes[identifier.stringValue] = delta;
    }
    gLast[identifier] = state;
  }
  gTreeKeys[hostId] = keys;
}

// ---- Blur. A frosted bar (a visual effect view) shows what is behind it only as a smear: text
// under it cannot be read. The region where it blurs at full strength is recorded as an element of
// its own (`bl`), because a mask often limits it to part of the layer's box.
static const void *kBlurToken = &kBlurToken;

// The part of a mask's frame (in its owner's coordinates) where it lets (nearly) everything through;
// CGRectNull when that cannot be told.
static CGRect solidPartOfMask(CALayer *mask) {
  CGRect frame = CGRectIsEmpty(mask.bounds) ? CGRectOffset(extentOf(mask), mask.frame.origin.x, mask.frame.origin.y) : mask.frame;
  if ([mask isKindOfClass:CAGradientLayer.class]) {
    CAGradientLayer *gradient = (CAGradientLayer *)mask;
    NSArray *colors = gradient.colors;
    NSUInteger count = colors.count;
    BOOL vertical = fabs(gradient.startPoint.x - gradient.endPoint.x) < 1e-6, horizontal = fabs(gradient.startPoint.y - gradient.endPoint.y) < 1e-6;
    if (count < 2 || vertical == horizontal) return CGRectNull;
    double low = vertical ? gradient.startPoint.y : gradient.startPoint.x, high = vertical ? gradient.endPoint.y : gradient.endPoint.x;
    int best = -1, bestLength = 0, run = -1;
    for (int step = 0; step <= 201; step++) {
      double alpha = 0;
      if (step <= 200) {
        // position u in the layer's unit space -> t along the gradient (clamped at its ends)
        double u = step / 200.0, t = fabs(high - low) < 1e-9 ? 0 : (u - low) / (high - low);
        t = MIN(1.0, MAX(0.0, t));
        for (NSUInteger index = 0; index + 1 < count; index++) {
          double a = gradient.locations.count == count ? [gradient.locations[index] doubleValue] : (double)index / (count - 1);
          double b = gradient.locations.count == count ? [gradient.locations[index + 1] doubleValue] : (double)(index + 1) / (count - 1);
          if (t < a && index == 0) { alpha = CGColorGetAlpha((__bridge CGColorRef)colors[0]); break; }
          if (t <= b || index + 2 == count) {
            double share = b - a < 1e-9 ? 1 : MIN(1.0, MAX(0.0, (t - a) / (b - a)));
            alpha = CGColorGetAlpha((__bridge CGColorRef)colors[index]) * (1 - share) + CGColorGetAlpha((__bridge CGColorRef)colors[index + 1]) * share;
            break;
          }
        }
      }
      if (alpha >= 0.9) { if (run < 0) run = step; }
      else if (run >= 0) { if (step - run > bestLength) { best = run; bestLength = step - run; } run = -1; }
    }
    if (best < 0) return CGRectZero;
    double from = best / 200.0, to = (best + bestLength - 1) / 200.0;
    return vertical ? CGRectMake(frame.origin.x, frame.origin.y + from * frame.size.height, frame.size.width, (to - from) * frame.size.height)
                    : CGRectMake(frame.origin.x + from * frame.size.width, frame.origin.y, (to - from) * frame.size.width, frame.size.height);
  }
  if ([mask isKindOfClass:CAShapeLayer.class]) return frame;
  if (!mask.contents && mask.backgroundColor && CGColorGetAlpha(mask.backgroundColor) >= 0.9 && !mask.sublayers.count) return frame;
  return CGRectNull;
}

// Where this layer blurs what lies behind it, in the root's coordinates; CGRectNull when it does not.
static CGRect blurredRegion(CALayer *presented, CALayer *root, CGRect clip) {
  id delegate = (presented.modelLayer ?: presented).delegate;
  if (![NSStringFromClass([delegate class]) containsString:@"VisualEffectBackdrop"]) return CGRectNull;
  BOOL blurs = NO;
  @try {
    for (id filter in presented.filters) {
      NSString *name = [filter respondsToSelector:@selector(name)] ? [filter name] : nil;
      if (![name isKindOfClass:NSString.class] || ![name.lowercaseString containsString:@"blur"]) continue;
      id radius = [filter valueForKey:@"inputRadius"];
      if ([radius respondsToSelector:@selector(doubleValue)] && [radius doubleValue] >= 8) blurs = YES;
    }
  } @catch (__unused id error) { return CGRectNull; }
  if (!blurs) return CGRectNull;
  CGRect region = CGRectIntersection([presented convertRect:presented.bounds toLayer:root], clip);
  for (CALayer *above = presented; above && !CGRectIsNull(region); above = above.superlayer) {
    if (above.mask) {
      CGRect solid = solidPartOfMask(above.mask);
      if (CGRectIsNull(solid)) return CGRectNull;
      region = CGRectIntersection(region, [above convertRect:solid toLayer:root]);
    }
    if (above == root) break;
  }
  return CGRectIsNull(region) || region.size.width < 1 || region.size.height < 1 ? CGRectNull : region;
}

// ---- A frame stamp, for checking the ledger against a screen recording (ML_STAMP=1). A strip of
// 16 black or white cells at the top edge of the first window spells the number of the refresh being
// sampled, so that every picture of a recording names the sample of the ledger it belongs to. It is
// set in the same transaction as whatever the app changes in that turn. From the left: white, black
// (the two references), the frame number modulo 4096 in 12 cells (highest bit first), their parity,
// white. The strip is not part of the app and is left out of the ledger.
static CALayer *gStamp;
static const CGRect kStampFrame = {{100, 0}, {64, 4}};
static void stampFrame(void) {
  [CATransaction begin];
  [CATransaction setDisableActions:YES];
  if (!gStamp) {
    UIWindow *host = nil;
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
      if ([scene isKindOfClass:UIWindowScene.class] && (host = ((UIWindowScene *)scene).windows.firstObject)) break;
    }
    if (host) {
      gStamp = [CALayer layer];
      gStamp.frame = kStampFrame;
      gStamp.zPosition = 1e6;
      for (int cell = 0; cell < 16; cell++) {
        CALayer *bit = [CALayer layer];
        bit.frame = CGRectMake(cell * 4, 0, 4, 4);
        [gStamp addSublayer:bit];
      }
      [host.layer addSublayer:gStamp];
    }
  }
  long value = gTickFrame & 0xFFF;
  BOOL parity = NO;
  for (int cell = 0; cell < 16 && gStamp; cell++) {
    BOOL white = cell == 0 || cell == 15;
    if (cell >= 2 && cell <= 13) { white = (value >> (13 - cell)) & 1; parity ^= white; }
    if (cell == 14) white = parity;
    gStamp.sublayers[cell].backgroundColor = (white ? UIColor.whiteColor : UIColor.blackColor).CGColor;
  }
  [CATransaction commit];
}

static void walk(CALayer *presented, CALayer *root, CGRect clip, double inheritedAlpha, BOOL turnedAbove, NSNumber *parent, int order, int depth,
                 NSMutableDictionary *changes, NSMutableArray *added, NSMutableSet *seen) {
  CALayer *model = presented.modelLayer ?: presented;
  if (model == gStamp) return;
  id view = model.delegate;
  NSString *given = [view isKindOfClass:UIView.class] ? (((UIView *)view).accessibilityIdentifier ?: @"") : @"";
  NSString *known = objc_getAssociatedObject(model, kKnownName);
  if (known && ![known isEqualToString:given]) [gIds removeObjectForKey:model];  // same view object, different thing
  if (!known || ![known isEqualToString:given]) objc_setAssociatedObject(model, kKnownName, given, OBJC_ASSOCIATION_COPY_NONATOMIC);
  BOOL isNew = NO;
  NSNumber *identifier = idOf(model, &isNew);
  [seen addObject:identifier];
  CGRect rect = [presented convertRect:extentOf(presented) toLayer:root];
  double alpha = presented.hidden ? 0 : inheritedAlpha * MIN(1.0, MAX(0.0, (double)presented.opacity));
  // The share of the layer left visible by clipping ancestors and the screen edge.
  CALayer *mask = presented.mask;
  if (mask) {
    // (a mask drawn as a path with no bounds of its own covers what its path covers)
    CGRect covered = CGRectIsEmpty(mask.bounds) ? CGRectOffset(extentOf(mask), mask.frame.origin.x, mask.frame.origin.y) : mask.frame;
    clip = CGRectIntersection(clip, [presented convertRect:covered toLayer:root]);
  }
  CGRect shown = CGRectIntersection(rect, clip);
  double area = rect.size.width * rect.size.height;
  double visible = area > 0 && !CGRectIsNull(shown) ? shown.size.width * shown.size.height / area : (area > 0 ? 0 : 1);
  CGAffineTransform transform = CATransform3DGetAffineTransform(presented.transform);
  // The element's own box: for a rotated layer the bounding box would read as a change of size.
  CGRect bounds = extentOf(presented);
  BOOL plain = !turnedAbove && CATransform3DIsIdentity(presented.transform);
  double trueW = rect.size.width, trueH = rect.size.height, rotation = 0;
  BOOL mirrored = NO;
  CGPoint px = CGPointZero, py = CGPointZero;
  if (!plain) {
    // Only a layer under some transform needs its corners followed through the tree.
    CGPoint p0 = [presented convertPoint:bounds.origin toLayer:root];
    px = [presented convertPoint:CGPointMake(CGRectGetMaxX(bounds), bounds.origin.y) toLayer:root];
    py = [presented convertPoint:CGPointMake(bounds.origin.x, CGRectGetMaxY(bounds)) toLayer:root];
    trueW = hypot(px.x - p0.x, px.y - p0.y);
    trueH = hypot(py.x - p0.x, py.y - p0.y);
    mirrored = (px.x - p0.x) * (py.y - p0.y) - (px.y - p0.y) * (py.x - p0.x) < -0.01;
    rotation = trueW < 0.01 ? 0 : (mirrored ? atan2(p0.y - px.y, p0.x - px.x) : atan2(px.y - p0.y, px.x - p0.x)) * 180 / M_PI;
  }
  BOOL turned = fabs(rotation) > 0.05;
  if (turned || mirrored) rect = CGRectMake((px.x + py.x) / 2 - trueW / 2, (px.y + py.y) / 2 - trueH / 2, trueW, trueH);
  NSMutableDictionary *state = [@{
    @"x": R(rect.origin.x, .1), @"y": R(rect.origin.y, .1), @"w": R(rect.size.width, .1), @"h": R(rect.size.height, .1),
    // (scale from the full transform: for a layer turned out of the screen plane the flat projection
    // would report the foreshortening as a change of scale)
    @"a": R(alpha, .001), @"s": R(sqrt(presented.transform.m11 * presented.transform.m11 + presented.transform.m12 * presented.transform.m12
                                       + presented.transform.m13 * presented.transform.m13), .001), @"o": @(order),
    @"bg": hexColor(presented.backgroundColor), @"v": R(visible, .01),
  } mutableCopy];
  id delegate = model.delegate;
  NSString *text = textOf(delegate);
  if (text) {
    state[@"txt"] = text;
    NSDictionary *style = styleOf(delegate);
    if (style[@"font"]) state[@"font"] = style[@"font"];
    if (style[@"tc"]) state[@"tc"] = style[@"tc"];
    // (the runs of a text quote it: none for a secure field's)
    if (style[@"spans"] && !secureFieldOf(delegate)) state[@"spans"] = style[@"spans"];
  }
  NSString *image = imageOf(model);
  if (image) state[@"img"] = image;
  if ([presented isKindOfClass:CAShapeLayer.class]) {
    CAShapeLayer *shape = (CAShapeLayer *)presented;
    state[@"se"] = R(shape.strokeEnd, .001);
    // what the shape draws: its line's colour and width, its fill, and where the line begins (in screen
    // points), so that a ring's colour and where its arc starts can be told without the pixels
    NSString *line = hexColor(shape.strokeColor);
    if (line.length && shape.lineWidth > 0) { state[@"sc"] = line; state[@"sw"] = R(shape.lineWidth, .1); }
    if ([shape.lineCap isEqualToString:kCALineCapRound]) state[@"cap"] = @"round";
    else if ([shape.lineCap isEqualToString:kCALineCapSquare]) state[@"cap"] = @"square";
    NSString *inside = hexColor(shape.fillColor);
    if (inside.length) state[@"sf"] = inside;
    if (shape.path) {
      __block CGPoint first = CGPointZero; __block BOOL found = NO;
      // the points the line passes through, in order (curve ends), to tell which way it turns
      CGPoint pointStore[64]; CGPoint *points = pointStore; __block int count = 0;
      CGPathApplyWithBlock(shape.path, ^(const CGPathElement *element) {
        if (!found && (element->type == kCGPathElementMoveToPoint)) { first = element->points[0]; found = YES; }
        int last = element->type == kCGPathElementAddCurveToPoint ? 2 : element->type == kCGPathElementAddQuadCurveToPoint ? 1 : 0;
        if (element->type != kCGPathElementCloseSubpath && count < 64) points[count++] = element->points[last];
      });
      if (found) {
        CGPoint at = [presented convertPoint:first toLayer:root];
        state[@"sp"] = @[R(at.x, .1), R(at.y, .1)];
      }
      if (count >= 3) {
        // (twice the signed area, on the screen where y grows downwards: positive turns clockwise)
        double area = 0;
        for (int k = 0; k < count; k++) {
          CGPoint a = [presented convertPoint:points[k] toLayer:root], b = [presented convertPoint:points[(k + 1) % count] toLayer:root];
          area += a.x * b.y - b.x * a.y;
        }
        if (fabs(area) > 1) state[@"sd"] = area > 0 ? @"cw" : @"ccw";
      }
    }
  }
  if (presented.shadowOpacity > 0.01 && presented.shadowColor) {
    // a shadow the layer casts: colour, strength, blur and offset (what a screenshot shows around it)
    NSString *shade = hexColor(presented.shadowColor);
    if (shade.length) state[@"sh"] = @[[shade substringToIndex:MIN(6, shade.length)], R(presented.shadowOpacity * (shade.length == 8 ? strtol([[shade substringFromIndex:6] UTF8String], NULL, 16) / 255.0 : 1), .01),
                                       R(presented.shadowRadius, .1), R(presented.shadowOffset.width, .1), R(presented.shadowOffset.height, .1)];
  }
  if (presented.borderWidth > 0) {
    NSString *edge = hexColor(presented.borderColor);
    if (edge.length) { state[@"bc"] = edge; state[@"bw"] = R(presented.borderWidth, .1); }
  } else if (!image) {
    NSDictionary *drawn = borderImageOf(model);
    if (drawn) [state addEntriesFromDictionary:drawn];
  }
  CATransform3D shape = presented.transform;
  if (fabs(shape.m13) + fabs(shape.m23) + fabs(shape.m31) + fabs(shape.m32) + fabs(shape.m14) + fabs(shape.m24) + fabs(shape.m34) > 1e-6) state[@"d3"] = @1;  // perspective or a flip: the box is a projection
  if (turned) state[@"r"] = R(rotation, .1);
  if (mirrored) state[@"mir"] = @1;
  if ([delegate isKindOfClass:UIScrollView.class] || fabs(presented.bounds.origin.x) > 0.05 || fabs(presented.bounds.origin.y) > 0.05) {
    state[@"ox"] = R(presented.bounds.origin.x, .1);
    state[@"oy"] = R(presented.bounds.origin.y, .1);
  }
  CGColorRef background = presented.backgroundColor;
  // Opaque: a solid background, or contents that cannot be seen through. A bitmap says so itself
  // (no alpha channel); the `opaque` flag alone is only a hint that image views often carry wrongly.
  BOOL solidContents = NO;
  if (model.opaque && model.contents) {
    id contents = model.contents;
    if (CFGetTypeID((__bridge CFTypeRef)contents) == CGImageGetTypeID()) {
      CGImageAlphaInfo info = CGImageGetAlphaInfo((__bridge CGImageRef)contents);
      solidContents = info == kCGImageAlphaNone || info == kCGImageAlphaNoneSkipLast || info == kCGImageAlphaNoneSkipFirst;
    } else {
      solidContents = YES;
    }
  }
  if (alpha > 0.995 && ((background && CGColorGetAlpha(background) > 0.995) || solidContents)) {
    state[@"op"] = @1;
    // rounded corners stay open: say by how much (a background is drawn rounded, contents only when clipped)
    CGFloat radius = MIN(presented.cornerRadius, MIN(rect.size.width, rect.size.height) / 2);
    if (radius > 0.5 && (!solidContents || presented.masksToBounds)) state[@"rad"] = R(radius, .1);
  } else if (background && CGColorGetAlpha(background) > 0.01) {
    // (a translucent fill is drawn rounded too: what a screenshot shows of its corners)
    CGFloat radius = MIN(presented.cornerRadius, MIN(rect.size.width, rect.size.height) / 2);
    if (radius > 0.5) state[@"rad"] = R(radius, .1);
  } else if (presented.masksToBounds && presented.cornerRadius > 0.5) {
    // (a container that clips what it holds to rounded corners, like a sheet: its contents show rounded)
    state[@"rad"] = R(MIN(presented.cornerRadius, MIN(rect.size.width, rect.size.height) / 2), .1);
  }
  NSString *surface = surfaceOf(model, delegate, text != nil || image != nil);
  if (parent) state[@"p"] = parent;
  if (surface) {
    state[@"surf"] = surface;
    // How many times it has redrawn itself: the only sign from inside the app that its pixels changed.
    NSNumber *redraws = objc_getAssociatedObject(model, kDisplayCount);
    if (redraws) state[@"sv"] = redraws;
  }
  if ([delegate isKindOfClass:UIView.class] && ((UIView *)delegate).accessibilityIdentifier.length) state[@"name"] = ((UIView *)delegate).accessibilityIdentifier;

  NSDictionary *previous = gLast[identifier];
  if (isNew || !previous) {
    NSMutableDictionary *entry = [state mutableCopy];
    entry[@"id"] = identifier;
    if (!entry[@"name"]) entry[@"name"] = nameOf(model);
    entry[@"depth"] = @(depth);
    if (parent) entry[@"parent"] = parent;
    [added addObject:entry];
  } else {
    NSMutableDictionary *delta = nil;
    for (NSString *key in previous) {
      if (!state[key]) {
        if (!delta) delta = [NSMutableDictionary new];
        delta[key] = NSNull.null;
      }
    }
    for (NSString *key in state) {
      if (![state[key] isEqual:previous[key]]) {
        if (!delta) delta = [NSMutableDictionary new];
        delta[key] = state[key];
      }
    }
    if (delta) changes[identifier.stringValue] = delta;
  }
  gLast[identifier] = state;

  if (alpha >= 0.9) {
    CGRect blurred = blurredRegion(presented, root, clip);
    if (!CGRectIsNull(blurred)) {
      id token = objc_getAssociatedObject(model, kBlurToken);
      if (!token) { token = [NSObject new]; objc_setAssociatedObject(model, kBlurToken, token, OBJC_ASSOCIATION_RETAIN_NONATOMIC); }
      BOOL fresh = NO;
      NSNumber *region = idOf(token, &fresh);
      [seen addObject:region];
      NSDictionary *told = @{@"x": R(blurred.origin.x, .1), @"y": R(blurred.origin.y, .1), @"w": R(blurred.size.width, .1), @"h": R(blurred.size.height, .1),
                             @"a": R(alpha, .001), @"s": @1, @"o": @0, @"bg": @"", @"v": @1, @"bl": @1, @"p": identifier};
      NSDictionary *before = gLast[region];
      if (fresh || !before) {
        NSMutableDictionary *entry = [told mutableCopy];
        entry[@"id"] = region; entry[@"name"] = @"blur-region"; entry[@"depth"] = @(depth + 1); entry[@"parent"] = identifier;
        [added addObject:entry];
      } else {
        NSMutableDictionary *delta = nil;
        for (NSString *key in told) if (![told[key] isEqual:before[key]]) { if (!delta) delta = [NSMutableDictionary new]; delta[key] = told[key]; }
        if (delta) changes[region.stringValue] = delta;
      }
      gLast[region] = told;
    }
  }

  if (alpha >= 0.002 && [view isKindOfClass:UIView.class] && [NSStringFromClass([view class]) containsString:@"SwiftUI"]) {
    @try { walkAccessible((UIView *)view, identifier, rect, CGRectIsNull(shown) ? CGRectZero : clip, alpha, depth, changes, added, seen); }
    @catch (__unused id error) {}
  }

  int index = 0;
  CGRect inner = presented.masksToBounds || mask ? (CGRectIsNull(shown) ? CGRectZero : shown) : clip;
  // Nothing inside an invisible layer can be seen, nor inside one that clips and is fully clipped,
  // nor (in practice) inside one lying more than its own size beyond the screen, such as the rows
  // a list keeps mounted far below. Their children are recorded when they come into view.
  if (alpha < 0.002) return;
  if ((presented.masksToBounds || mask) && visible <= 0 && area > 0) return;
  if (area > 0 && !CGRectIntersectsRect(CGRectInset(rect, -rect.size.width, -rect.size.height), root.bounds)) return;
  BOOL turnedBelow = turnedAbove || !CATransform3DIsIdentity(presented.transform) || !CATransform3DIsIdentity(presented.sublayerTransform);
  // Paint order is zPosition first, then position in the list: a background layer added last
  // with a negative zPosition (React Native does this) is under its siblings, not over them.
  NSArray<CALayer *> *children = presented.sublayers;
  BOOL raised = NO;
  for (CALayer *child in children) if (child.zPosition != 0) { raised = YES; break; }
  if (raised) {
    children = [children sortedArrayWithOptions:NSSortStable usingComparator:^NSComparisonResult(CALayer *a, CALayer *b) {
      return a.zPosition < b.zPosition ? NSOrderedAscending : a.zPosition > b.zPosition ? NSOrderedDescending : NSOrderedSame;
    }];
  }
  for (CALayer *child in children) walk(child, root, inner, alpha, turnedBelow, identifier, index++, depth + 1, changes, added, seen);
}

static double gWalk[240];
static int gWalkCount;
static CFTimeInterval gPerfAt;
static BOOL gWroteFrame;

static int compareDouble(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return d < 0 ? -1 : d > 0; }

static void notePerf(double ms) {
  if (gWalkCount < 240) gWalk[gWalkCount++] = ms;
  CFTimeInterval now = CACurrentMediaTime();
  if (now - gPerfAt < 1 || !gWalkCount) return;
  if (gWroteFrame) {
    qsort(gWalk, gWalkCount, sizeof(double), compareDouble);
    emit(@{@"perf": @{@"t": R(now, .0001), @"walk_ms_p50": R(gWalk[gWalkCount / 2], .01), @"walk_ms_max": R(gWalk[gWalkCount - 1], .01), @"elements": @(gLast.count)}});
  }
  gWalkCount = 0;
  gPerfAt = now;
  gWroteFrame = NO;
}

static void sampleFrame(void) {
  NSMutableDictionary *changes = [NSMutableDictionary new];
  NSMutableArray *added = [NSMutableArray new];
  NSMutableSet *seen = [NSMutableSet new];
  if (gTreeCostTotalMs > 0) gTreeCostMs = 0.7 * gTreeCostMs + 0.3 * gTreeCostTotalMs;
  gTreeCostTotalMs = 0;
  for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
    if (![scene isKindOfClass:UIWindowScene.class]) continue;
    int order = 0;
    for (UIWindow *window in ((UIWindowScene *)scene).windows) {
      CALayer *root = window.layer.presentationLayer ?: window.layer;
      walk(root, root, root.bounds, 1, NO, nil, order++, 0, changes, added, seen);
      // The bands the system keeps for its own bars: what lies wholly inside them is under the
      // status bar or the home indicator, however the layer tree describes it.
      static UIEdgeInsets known;
      static BOOL told;
      UIEdgeInsets safe = window.safeAreaInsets;
      if (order == 1 && (!told || !UIEdgeInsetsEqualToEdgeInsets(safe, known))) {
        known = safe; told = YES;
        emit(@{@"ev": @{@"kind": @"safe", @"t": R(CACurrentMediaTime(), .0001),
                        @"to": @[R(safe.top, .1), R(safe.left, .1), R(safe.bottom, .1), R(safe.right, .1)]}});
      }
      // the status bar's text: dark or light (the system draws it, over the app)
      static NSInteger lastStyle = -1;
      if (order == 1) {
        UIStatusBarStyle style = ((UIWindowScene *)scene).statusBarManager.statusBarStyle;
        BOOL hidden = ((UIWindowScene *)scene).statusBarManager.statusBarHidden;
        NSInteger code = hidden ? 9 : (NSInteger)style;
        if (code != lastStyle) {
          lastStyle = code;
          NSString *name = hidden ? @"hidden" : style == UIStatusBarStyleLightContent ? @"light" : style == UIStatusBarStyleDarkContent ? @"dark" : @"default";
          emit(@{@"ev": @{@"kind": @"statusbar", @"t": R(CACurrentMediaTime(), .0001), @"style": name,
                          @"dark": @(window.traitCollection.userInterfaceStyle == UIUserInterfaceStyleDark)}});
        }
      }
    }
  }
  NSMutableArray *gone = [NSMutableArray new];
  for (NSNumber *identifier in gLast.allKeys) {
    if (![seen containsObject:identifier]) { [gone addObject:identifier]; [gLast removeObjectForKey:identifier]; }
  }
  gChangedLastFrame = changes.count || added.count || gone.count;
  if (gChangedLastFrame) gLastChangeFrame = gTick;
  if (!changes.count && !added.count && !gone.count) return;
  NSMutableDictionary *frame = [@{@"f": @(gTickFrame), @"t": R(gLinkTime, .0001), @"tt": R(gLinkTarget, .0001), @"now": R(CACurrentMediaTime(), .0001)} mutableCopy];
  if (changes.count) frame[@"ch"] = changes;
  if (added.count) frame[@"new"] = added;
  if (gone.count) frame[@"gone"] = gone;
  emit(frame);
  fflush(gOut);
  gWroteFrame = YES;
}

static void noteEvent(NSDictionary *event);
static void actionPosted(__unused CFNotificationCenterRef center, __unused void *observer, __unused CFNotificationName name,
                         __unused const void *object, __unused CFDictionaryRef info) {
  dispatch_async(dispatch_get_main_queue(), ^{ noteEvent(@{@"kind": @"action"}); });
}

static void noteEvent(NSDictionary *event) {
  NSMutableDictionary *record = [event mutableCopy];
  record[@"t"] = R(CACurrentMediaTime(), .0001);
  emit(@{@"ev": record});
  if (gOut) fflush(gOut);
}

// The user's (or a driver's) touches as the app receives them: the exact time and place of the
// action, without any help from whoever performs it.
static void (*gOriginalSendEvent)(id, SEL, UIEvent *);
static void ledgerSendEvent(UIApplication *self, SEL command, UIEvent *event) {
  @try {
    if (event.type == UIEventTypeTouches && gOut) {
      for (UITouch *touch in event.allTouches) {
        NSString *phase = touch.phase == UITouchPhaseBegan ? @"down" : touch.phase == UITouchPhaseEnded ? @"up"
                        : touch.phase == UITouchPhaseCancelled ? @"cancel" : nil;
        if (!phase) continue;
        CGPoint at = [touch locationInView:nil];
        if (touch.window) at = [touch.window convertPoint:at toWindow:nil];
        emit(@{@"ev": @{@"kind": @"touch", @"phase": phase, @"t": R(touch.timestamp, .0001),
                        @"at": @[R(at.x, .1), R(at.y, .1)]}});
      }
      fflush(gOut);
    }
  } @catch (__unused id error) {}
  gOriginalSendEvent(self, command, event);
}

@interface MLTicker : NSObject
@end
@implementation MLTicker
// The display link only wakes the run loop on every refresh and stamps the frame. Sampling
// happens after Core Animation has committed this turn's changes (see the observer below).
- (void)tick:(CADisplayLink *)link {
  // A refresh the main thread missed: nothing the app sets per frame could change on screen,
  // while animations already handed to the render server kept running.
  // (Not when the app was away from the screen in the meantime: a refresh can still come while it goes to the background.)
  if (UIApplication.sharedApplication.applicationState == UIApplicationStateBackground) gAwayAt = link.timestamp;
  if (gLinkTime > 0 && gAwayAt < gLinkTime && link.timestamp - gLinkTime > 1.6 * MAX(link.duration, link.targetTimestamp - link.timestamp)) {
    emit(@{@"stall": @{@"from": R(gLinkTime, .0001), @"to": R(link.timestamp, .0001), @"ms": R((link.timestamp - gLinkTime) * 1000, 1)}});
    // (written out at once: when nothing changes afterwards no later record would flush it, and a
    // late sample without its stall record reads as if it had been taken on time)
    if (gOut) fflush(gOut);
  }
  // A variable-refresh display (ProMotion) changes its rate while the app runs: say when.
  static double rate;
  double current = link.targetTimestamp > link.timestamp ? round(1 / (link.targetTimestamp - link.timestamp)) : 0;
  if (rate == 0) rate = UIScreen.mainScreen.maximumFramesPerSecond;
  if (current > 0 && fabs(current - rate) > 0.5) {
    rate = current;
    emit(@{@"ev": @{@"kind": @"rate", @"t": R(link.timestamp, .0001), @"fps": @(current)}});
  }
  gFrame++;
  gTick++;
  // (a refresh keeps its number even when the app then blocks before the sample is written and the
  // second thread counts on in the meantime)
  gTickFrame = gFrame;
  static int stamping = -1;
  if (stamping < 0) stamping = getenv("ML_STAMP") != NULL;
  if (stamping) @try { stampFrame(); } @catch (__unused id error) {}
  gTicked = YES;
  gLinkTime = link.timestamp;
  gLinkTarget = link.targetTimestamp;
  gMainTickWall = CACurrentMediaTime();
}

// ---- The second thread (see "Sampling while the main thread is blocked").
static void offMainRead(CALayer *presented, CALayer *root, double inheritedAlpha, NSMutableDictionary *changes, int depth) {
  if (!presented || depth > 40) return;
  CALayer *model = presented.modelLayer ?: presented;
  // (a layer the main thread has changed since it last finished a turn, or one it had not marked,
  // says nothing of the screen: it and what it holds are left to the main thread's next sample)
  NSNumber *mark = [gModelMarks objectForKey:model];
  if (!mark || mark.unsignedLongLongValue != modelMark(model)) return;
  double alpha = presented.hidden ? 0 : inheritedAlpha * MIN(1.0, MAX(0.0, (double)presented.opacity));
  NSNumber *identifier = [gIds objectForKey:model];
  if (identifier) {
    CGRect rect = [presented convertRect:extentOf(presented) toLayer:root];
    // (only what a plain move, resize or fade changes: a turned layer keeps the box the main thread last gave it)
    if (CATransform3DIsAffine(presented.transform) && fabs(presented.transform.m12) < 1e-6 && fabs(presented.transform.m21) < 1e-6) {
      NSDictionary *state = @{@"x": R(rect.origin.x, .1), @"y": R(rect.origin.y, .1), @"w": R(rect.size.width, .1), @"h": R(rect.size.height, .1), @"a": R(alpha, .001)};
      NSDictionary *before = gOffLast[identifier] ?: gLast[identifier];
      if (before) {
        NSMutableDictionary *delta = nil;
        for (NSString *key in state) if (![state[key] isEqual:before[key]]) { if (!delta) delta = [NSMutableDictionary new]; delta[key] = state[key]; }
        if (delta) { changes[identifier.stringValue] = delta; gOffLast[identifier] = state; }
      }
    }
  }
  if (alpha < 0.002) return;
  for (CALayer *child in presented.sublayers) offMainRead(child, root, alpha, changes, depth + 1);
}

- (void)offMain:(CADisplayLink *)link {
  CFTimeInterval now = CACurrentMediaTime();
  double frame = MAX(link.duration, link.targetTimestamp - link.timestamp);
  if (gMainTickWall == 0 || now - gMainTickWall < 2.0 * frame) { if (gOffLast.count) [gOffLast removeAllObjects]; return; }  // the main thread is answering
  if (gLastHandOver >= gLastFinished) return;  // the blocked turn itself handed something over: the screen has not got it yet
  if (!gAnimated.count || atomic_load(&gMainBusy)) return;
  NSMutableDictionary *changes = [NSMutableDictionary new];
  // Core Animation's lock first, then this thread's flag: while the flag is up this thread waits on nothing,
  // so the main thread, which waits for the flag to drop, can never wait on itself through it.
  [CATransaction lock];
  atomic_store(&gOffBusy, 1);
  if (atomic_load(&gMainBusy)) { atomic_store(&gOffBusy, 0); [CATransaction unlock]; return; }
  tInRecorder++;
  @try {
    for (CALayer *layer in gAnimated.allObjects) {
      if (!layer.animationKeys.count) continue;
      CALayer *presented = layer.presentationLayer;
      if (!presented) continue;
      CALayer *root = presented;
      double above = 1;
      for (CALayer *up = presented.superlayer; up; up = up.superlayer) { root = up; above *= up.hidden ? 0 : MIN(1.0, MAX(0.0, (double)up.opacity)); }
      if (above < 0.002) continue;
      offMainRead(presented, root, above, changes, 0);
    }
  } @catch (__unused id error) {}
  tInRecorder--;
  atomic_store(&gOffBusy, 0);
  [CATransaction unlock];
  @try {
    if (changes.count) {
      gFrame++;
      // (stamped like the main thread's samples, which are read about one refresh after the time they carry)
      emit(@{@"f": @(gFrame), @"t": R(now - frame, .0001), @"now": R(now, .0001), @"off": @1, @"ch": changes});
      if (gOut) fflush(gOut);
    }
  } @catch (__unused id error) {}
}

- (void)offMainLoop {
  @autoreleasepool {
    gOffLast = [NSMutableDictionary new];
    CADisplayLink *link = [CADisplayLink displayLinkWithTarget:self selector:@selector(offMain:)];
    [link addToRunLoop:NSRunLoop.currentRunLoop forMode:NSDefaultRunLoopMode];
    [NSRunLoop.currentRunLoop run];
  }
}
@end

static MLTicker *gTicker;

// A diagnostic, off unless asked for: on the Darwin notification `lab.motion.axdump` the whole
// accessibility tree as the runtime reports it is written beside the ledger (ML_LEDGER_OUT + ".ax.txt").
static void dumpAccessible(id element, NSMutableString *out, int depth, int *budget) {
  if (!element || depth > 40 || (*budget)-- <= 0) return;
  @try {
    NSString *label = [element respondsToSelector:@selector(accessibilityLabel)] ? [element accessibilityLabel] : nil;
    NSString *identifier = [element respondsToSelector:@selector(accessibilityIdentifier)] ? [element accessibilityIdentifier] : nil;
    CGRect frame = [element respondsToSelector:@selector(accessibilityFrame)] ? [element accessibilityFrame] : CGRectZero;
    BOOL isView = [element isKindOfClass:UIView.class];
    [out appendFormat:@"%*s%@%@ id=%@ label=%@ el=%d %.0f,%.0f %.0fx%.0f\n", depth * 2, "", isView ? @"V " : @"- ", NSStringFromClass([element class]),
     [identifier isKindOfClass:NSString.class] ? identifier : @"", [label isKindOfClass:NSString.class] ? [label substringToIndex:MIN((NSUInteger)40, label.length)] : @"",
     [element respondsToSelector:@selector(isAccessibilityElement)] ? (int)[element isAccessibilityElement] : -1,
     frame.origin.x, frame.origin.y, frame.size.width, frame.size.height];
    NSArray *children = [element respondsToSelector:@selector(accessibilityElements)] ? [element accessibilityElements] : nil;
    if (!children.count && [element respondsToSelector:@selector(accessibilityElementCount)]) {
      NSInteger count = [element accessibilityElementCount];
      NSMutableArray *found = [NSMutableArray new];
      if (count > 0 && count != NSNotFound && count < 2000) for (NSInteger index = 0; index < count; index++) {
        id child = [element accessibilityElementAtIndex:index];
        if (child) [found addObject:child];
      }
      children = found;
    }
    if (children.count) [out appendFormat:@"%*s (its accessibility elements: %lu)\n", depth * 2, "", (unsigned long)children.count];
    for (id child in children) dumpAccessible(child, out, depth + 1, budget);
    if (isView) {
      NSSet *listed = [NSSet setWithArray:children ?: @[]];
      for (UIView *child in ((UIView *)element).subviews) if (![listed containsObject:child]) dumpAccessible(child, out, depth + 1, budget);
    }
  } @catch (__unused id error) {}
}

static void dumpPosted(__unused CFNotificationCenterRef center, __unused void *observer, __unused CFNotificationName name,
                       __unused const void *object, __unused CFDictionaryRef info) {
  dispatch_async(dispatch_get_main_queue(), ^{
    NSMutableString *out = [NSMutableString new];
    int budget = 6000;
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
      if (![scene isKindOfClass:UIWindowScene.class]) continue;
      for (UIWindow *window in ((UIWindowScene *)scene).windows) dumpAccessible(window, out, 0, &budget);
    }
    NSString *path = [@(getenv("ML_LEDGER_OUT") ?: "/tmp/ledger") stringByAppendingString:@".ax.txt"];
    [out writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil];
    // and every layer that filters what lies behind it (blur, glass), with its filters as the system names them
    NSMutableString *filtered = [NSMutableString new];
    void (^__block visit)(CALayer *, int) = nil;
    void (^__weak __block weakVisit)(CALayer *, int) = nil;
    visit = ^(CALayer *layer, int depth) {
      NSString *cls = NSStringFromClass([layer class]);
      @try {
        NSArray *filters = layer.filters, *backs = layer.backgroundFilters;
        if (filters.count || backs.count || [cls containsString:@"Backdrop"] || [cls containsString:@"SDF"] || [cls containsString:@"Glass"]) {
          CGRect rect = [layer convertRect:layer.bounds toLayer:nil];
          NSMutableArray *names = [NSMutableArray new];
          for (id filter in [(filters ?: @[]) arrayByAddingObjectsFromArray:(backs ?: @[])]) {
            NSString *name = [filter respondsToSelector:@selector(name)] ? [filter name] : [filter description];
            id radius = nil;
            @try { radius = [filter valueForKey:@"inputRadius"]; } @catch (__unused id e) {}
            [names addObject:[NSString stringWithFormat:@"%@(%@)", name, radius ?: @"-"]];
          }
          id delegate = layer.delegate;
          [filtered appendFormat:@"%*s%@ view=%@ mask=%@ %.0f,%.0f %.0fx%.0f a=%.2f filters=%@\n", depth, "", cls, delegate ? NSStringFromClass([delegate class]) : @"-",
           layer.mask ? NSStringFromClass([layer.mask class]) : @"-", rect.origin.x, rect.origin.y, rect.size.width, rect.size.height, layer.opacity, [names componentsJoinedByString:@","]];
          for (CALayer *above = layer; above; above = above.superlayer) {
            CALayer *mask = above.mask;
            if (!mask) continue;
            CGRect covered = [above convertRect:mask.frame toLayer:nil];
            NSMutableString *detail = [NSMutableString new];
            if ([mask isKindOfClass:CAGradientLayer.class]) {
              CAGradientLayer *gradient = (CAGradientLayer *)mask;
              NSMutableArray *alphas = [NSMutableArray new];
              for (id color in gradient.colors) [alphas addObject:@(CGColorGetAlpha((__bridge CGColorRef)color))];
              [detail appendFormat:@" alphas=%@ locations=%@ start=%.2f,%.2f end=%.2f,%.2f", [alphas componentsJoinedByString:@"/"],
               [gradient.locations componentsJoinedByString:@"/"], gradient.startPoint.x, gradient.startPoint.y, gradient.endPoint.x, gradient.endPoint.y];
            } else {
              [detail appendFormat:@" contents=%@ sublayers=%lu bg=%@", mask.contents ? @"yes" : @"no", (unsigned long)mask.sublayers.count, mask.backgroundColor ? @"yes" : @"no"];
            }
            [filtered appendFormat:@"%*s  ^ mask on %@: %@ %.0f,%.0f %.0fx%.0f%@\n", depth, "", NSStringFromClass([above class]), NSStringFromClass([mask class]),
             covered.origin.x, covered.origin.y, covered.size.width, covered.size.height, detail];
          }
        }
      } @catch (__unused id error) {}
      for (CALayer *child in layer.sublayers) weakVisit(child, depth + 1);
    };
    weakVisit = visit;
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
      if (![scene isKindOfClass:UIWindowScene.class]) continue;
      for (UIWindow *window in ((UIWindowScene *)scene).windows) visit(window.layer, 0);
    }
    [filtered writeToFile:[@(getenv("ML_LEDGER_OUT") ?: "/tmp/ledger") stringByAppendingString:@".filters.txt"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    // and SwiftUI's own view-debug data for every hosting view (only when ML_SWIFTUI_DEBUG asked for it at launch)
    if (getenv("ML_SWIFTUI_DEBUG")) {
      int index = 0;
      NSMutableArray<UIView *> *queue = [NSMutableArray new];
      for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if ([scene isKindOfClass:UIWindowScene.class]) [queue addObjectsFromArray:((UIWindowScene *)scene).windows];
      }
      while (queue.count) {
        UIView *view = queue.firstObject; [queue removeObjectAtIndex:0];
        [queue addObjectsFromArray:view.subviews];
        SEL selector = NSSelectorFromString(@"makeViewDebugData");
        if ([NSStringFromClass([view class]) containsString:@"UIHostingView"] && [view respondsToSelector:selector]) {
          @try {
            CFTimeInterval began = CACurrentMediaTime();
            NSData *data = ((NSData *(*)(id, SEL))objc_msgSend)(view, selector);
            NSString *path = [NSString stringWithFormat:@"%@.swiftui.%d.json", @(getenv("ML_LEDGER_OUT") ?: "/tmp/ledger"), index++];
            [data writeToFile:path atomically:YES];
            NSLog(@"lab.motion swiftui debug %@ %lu bytes %.1f ms", NSStringFromClass([view class]), (unsigned long)data.length, (CACurrentMediaTime() - began) * 1000);
          } @catch (__unused id error) {}
        }
      }
    }
  });
}

static void start(void) {
  if (gTicker) return;
  NSString *path = @(getenv("ML_LEDGER_OUT") ?: "");
  if (!path.length) {
    // (Library/Caches: not backed up, and not shown to the app's own file lists)
    NSString *caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
    path = [caches stringByAppendingPathComponent:@"lab.motion.ledger.jsonl"];
  }
  gOut = fopen(path.fileSystemRepresentation, "w");
  CGRect screen = UIScreen.mainScreen.bounds;
  // t0 and wall are read together: on a device the Mac maps its own clock to the recorder's through them
  // (both clocks are set by the network), as on Android
  struct timeval wall;
  gettimeofday(&wall, NULL);
  CFTimeInterval t0 = CACurrentMediaTime();
  NSMutableDictionary *header = [@{@"v": @2, @"platform": @(TARGET_OS_SIMULATOR ? "ios-sim" : "ios"),
                   @"screen": @[@(screen.size.width), @(screen.size.height)], @"scale": @(UIScreen.mainScreen.scale),
                   @"fps": @(UIScreen.mainScreen.maximumFramesPerSecond), @"t0": R(t0, .0001),
                   @"wall": @(round((wall.tv_sec + wall.tv_usec / 1e6) * 1000) / 1000), @"clock": @"CACurrentMediaTime"} mutableCopy];
#if !TARGET_OS_SIMULATOR
  // (on a device: the app's data container, where the physical-iPhone tooling can put files the app may load)
  header[@"home"] = NSHomeDirectory();
#endif
  emit(@{@"hdr": header});
  enableAccessibility();
  gTicker = [MLTicker new];
  CADisplayLink *link = [CADisplayLink displayLinkWithTarget:gTicker selector:@selector(tick:)];
  [link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
  if (!getenv("ML_NO_OFFMAIN")) {
    NSThread *second = [[NSThread alloc] initWithTarget:gTicker selector:@selector(offMainLoop) object:nil];
    second.name = @"lab.motion.offmain";
    second.qualityOfService = NSQualityOfServiceUserInteractive;
    [second start];
  }
  // Core Animation commits in a before-waiting observer of order 2000000; this one runs after it.
  CFRunLoopObserverRef observer = CFRunLoopObserverCreateWithHandler(NULL, kCFRunLoopBeforeWaiting, true, 2500000,
    ^(__unused CFRunLoopObserverRef o, __unused CFRunLoopActivity activity) {
      if (!gTicked) { gLastFinished = CACurrentMediaTime(); return; }
      gTicked = NO;
      CFTimeInterval began = CACurrentMediaTime();
      mainEnter();
      tInRecorder++;
      @try { sampleFrame(); } @catch (id error) {
        // (said once: a sample that always fails leaves a ledger with no frames, which is otherwise silent)
        static BOOL said;
        // (anything can be thrown, not only an NSException: only that has a call stack to ask for)
        if (!said) {
          said = YES;
          NSArray *stack = [error isKindOfClass:NSException.class] ? [(NSException *)error callStackSymbols] : nil;
          NSLog(@"lab.motion: a frame sample failed: %@ %@", error, stack ?: @"(no call stack: not an NSException)");
        }
      }
      // What the layers under an animation say of themselves now, with this turn's changes handed over:
      // the second thread trusts a layer only while it still says the same.
      @try {
        if (!gModelMarks) gModelMarks = [NSMapTable weakToStrongObjectsMapTable];
        int budget = 600;
        for (CALayer *layer in gAnimated.allObjects) if (layer.animationKeys.count) markModels(layer, &budget, 0);
      } @catch (__unused id error) {}
      tInRecorder--;
      mainLeave();
      gLastFinished = CACurrentMediaTime();
      notePerf((CACurrentMediaTime() - began) * 1000);
      // What the walk itself caused (a view built while its accessibility was read) is declared now:
      // handed over after this turn's commit, it reaches the screen with the next one.
      declareDeferred();
    });
  CFRunLoopAddObserver(CFRunLoopGetMain(), observer, kCFRunLoopCommonModes);
  // What the layer tree does not show: the keyboard is drawn by another process, and so is a
  // system prompt, which only shows here as the app losing focus.
  NSNotificationCenter *center = NSNotificationCenter.defaultCenter;
  for (NSString *name in @[UIKeyboardWillShowNotification, UIKeyboardWillHideNotification]) {
    [center addObserverForName:name object:nil queue:NSOperationQueue.mainQueue usingBlock:^(NSNotification *note) {
      CGRect frame = [note.userInfo[UIKeyboardFrameEndUserInfoKey] CGRectValue];
      noteEvent(@{@"kind": @"keyboard", @"show": @([note.name isEqualToString:UIKeyboardWillShowNotification]),
                  @"to": @[R(frame.origin.x, .1), R(frame.origin.y, .1), R(frame.size.width, .1), R(frame.size.height, .1)],
                  @"dur": R([note.userInfo[UIKeyboardAnimationDurationUserInfoKey] doubleValue], .001)});
    }];
  }
  [center addObserverForName:UIApplicationWillResignActiveNotification object:nil queue:NSOperationQueue.mainQueue
                  usingBlock:^(__unused NSNotification *note) { noteEvent(@{@"kind": @"inactive"}); }];
  [center addObserverForName:UIApplicationDidBecomeActiveNotification object:nil queue:NSOperationQueue.mainQueue
                  usingBlock:^(__unused NSNotification *note) { noteEvent(@{@"kind": @"active"}); }];
  CFNotificationCenterAddObserver(CFNotificationCenterGetDarwinNotifyCenter(), NULL, actionPosted, CFSTR("lab.motion.action"), NULL,
                                  CFNotificationSuspensionBehaviorDeliverImmediately);
  CFNotificationCenterAddObserver(CFNotificationCenterGetDarwinNotifyCenter(), NULL, dumpPosted, CFSTR("lab.motion.axdump"), NULL,
                                  CFNotificationSuspensionBehaviorDeliverImmediately);
  for (NSString *name in @[UIApplicationDidEnterBackgroundNotification, UIApplicationWillEnterForegroundNotification,
                           UISceneDidEnterBackgroundNotification, UISceneWillEnterForegroundNotification]) {
    [center addObserverForName:name object:nil queue:NSOperationQueue.mainQueue usingBlock:^(__unused NSNotification *note) { noteAway(); }];
  }
  [center addObserverForName:UISceneWillDeactivateNotification object:nil queue:NSOperationQueue.mainQueue
                  usingBlock:^(__unused NSNotification *note) { noteEvent(@{@"kind": @"inactive"}); }];
  [center addObserverForName:UISceneDidActivateNotification object:nil queue:NSOperationQueue.mainQueue
                  usingBlock:^(__unused NSNotification *note) { noteEvent(@{@"kind": @"active"}); }];
}

// Whether this launch records. With ML_LEDGER_OUT (session.py on a simulator) or ML_RECORD it does. Built into a
// device app the recorder loads at every launch, however the app was started, and records only while the
// app's Library/Caches/lab.motion.on begins with 1 (the physical-iPhone tooling writes it; not in this release);
// otherwise it changes nothing.
static BOOL recordingWanted(void) {
  if (getenv("ML_LEDGER_OUT") || getenv("ML_RECORD")) return YES;
  const char *home = getenv("HOME");
  if (!home) return NO;
  char path[PATH_MAX];
  snprintf(path, sizeof path, "%s/Library/Caches/lab.motion.on", home);
  FILE *flag = fopen(path, "r");
  if (!flag) return NO;
  int first = fgetc(flag);
  fclose(flag);
  return first == '1';
}

__attribute__((constructor)) static void ledgerLoad(void) {
  if (!recordingWanted()) {
    NSLog(@"lab.motion recorder loaded, not recording (no ML_LEDGER_OUT, ML_RECORD or Library/Caches/lab.motion.on)");
    return;
  }
  // SwiftUI records what its view-debug data needs only when this is set before its first graph is built.
  if (getenv("ML_SWIFTUI_DEBUG")) setenv("SWIFTUI_VIEW_DEBUG", getenv("ML_SWIFTUI_DEBUG"), 1);
  gIds = [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsWeakMemory | NSPointerFunctionsObjectPointerPersonality
                               valueOptions:NSPointerFunctionsStrongMemory];
  gLast = [NSMutableDictionary new];
  Method method = class_getInstanceMethod(CALayer.class, @selector(addAnimation:forKey:));
  gOriginalAdd = (void (*)(id, SEL, CAAnimation *, NSString *))method_getImplementation(method);
  method_setImplementation(method, (IMP)ledgerAddAnimation);
  Method send = class_getInstanceMethod(UIApplication.class, @selector(sendEvent:));
  gOriginalSendEvent = (void (*)(id, SEL, UIEvent *))method_getImplementation(send);
  method_setImplementation(send, (IMP)ledgerSendEvent);
  Method display = class_getInstanceMethod(CALayer.class, @selector(display));
  gOriginalDisplay = (void (*)(id, SEL))method_getImplementation(display);
  method_setImplementation(display, (IMP)ledgerDisplay);
  [NSNotificationCenter.defaultCenter addObserverForName:UIApplicationDidFinishLaunchingNotification object:nil queue:NSOperationQueue.mainQueue
                                              usingBlock:^(__unused NSNotification *note) { start(); }];
}
