#include <jni.h>

/* ART TI entry point. Load the unmodified recorder dex with the target APK's loader as parent. */
JNIEXPORT jint JNICALL Agent_OnAttach(JavaVM *vm, char *dex_path, void *reserved) {
    (void) reserved;
    JNIEnv *env = 0;
    if (dex_path == 0 || !*dex_path || (*vm)->GetEnv(vm, (void **) &env, JNI_VERSION_1_6) != JNI_OK) {
        return JNI_ERR;
    }

    jclass thread = (*env)->FindClass(env, "android/app/ActivityThread");
    if (thread == 0) goto failed;
    jmethodID current_application = (*env)->GetStaticMethodID(env, thread, "currentApplication",
        "()Landroid/app/Application;");
    if (current_application == 0) goto failed;
    jobject app = (*env)->CallStaticObjectMethod(env, thread, current_application);
    if (app == 0 || (*env)->ExceptionCheck(env)) goto failed;

    jclass context = (*env)->FindClass(env, "android/content/Context");
    if (context == 0) goto failed;
    jmethodID get_loader = (*env)->GetMethodID(env, context, "getClassLoader", "()Ljava/lang/ClassLoader;");
    if (get_loader == 0) goto failed;
    jobject parent = (*env)->CallObjectMethod(env, app, get_loader);
    if (parent == 0 || (*env)->ExceptionCheck(env)) goto failed;
    jclass dex_loader = (*env)->FindClass(env, "dalvik/system/DexClassLoader");
    if (dex_loader == 0) goto failed;
    jmethodID constructor = (*env)->GetMethodID(env, dex_loader, "<init>",
        "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/ClassLoader;)V");
    if (constructor == 0) goto failed;
    jstring path = (*env)->NewStringUTF(env, dex_path);
    if (path == 0) goto failed;
    jobject loader = (*env)->NewObject(env, dex_loader, constructor, path, 0, 0, parent);
    if (loader == 0 || (*env)->ExceptionCheck(env)) goto failed;
    jmethodID load_class = (*env)->GetMethodID(env, dex_loader, "loadClass", "(Ljava/lang/String;)Ljava/lang/Class;");
    if (load_class == 0) goto failed;
    jstring name = (*env)->NewStringUTF(env, "lab.ledger.Recorder");
    if (name == 0) goto failed;
    jclass recorder = (jclass) (*env)->CallObjectMethod(env, loader, load_class, name);
    if (recorder == 0 || (*env)->ExceptionCheck(env)) goto failed;
    jmethodID start = (*env)->GetStaticMethodID(env, recorder, "start", "(Landroid/app/Application;)V");
    if (start == 0) goto failed;
    (*env)->CallStaticVoidMethod(env, recorder, start, app);
    if (!(*env)->ExceptionCheck(env)) return JNI_OK;

failed:
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionDescribe(env);
        (*env)->ExceptionClear(env);
    }
    return JNI_ERR;
}
