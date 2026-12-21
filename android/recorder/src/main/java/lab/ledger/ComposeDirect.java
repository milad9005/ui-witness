package lab.ledger;

import androidx.compose.ui.node.LayoutNode;
import androidx.compose.ui.node.NodeCoordinator;

/**
 * Direct calls to members that Kotlin marks internal to Compose UI but that are public methods in
 * its bytecode. Java does not see Kotlin's `internal`, so these are plain virtual calls, where the
 * same values read by reflection cost a native transition each (a sample reads them for every
 * coordinator of the screen). Compiled against Compose UI 1.12.1: in an app with another version a
 * missing member throws a LinkageError at its first call, and the caller goes back to reflection.
 */
final class ComposeDirect {
    private ComposeDirect() {}

    /** The coordinator this one is drawn in (its `wrappedBy`). */
    static Object wrappedBy(Object coordinator) {
        return ((NodeCoordinator) coordinator).getWrappedBy$ui();
    }

    /** Whether the coordinator is a layout node's innermost one (nothing wrapped inside it). */
    static boolean innermost(Object coordinator) {
        return ((NodeCoordinator) coordinator).getWrapped$ui() == null;
    }

    /** The layer the coordinator draws in, or null (its `layer`). */
    static Object layer(Object coordinator) {
        return ((NodeCoordinator) coordinator).getLayer();
    }

    /** The modifier chain a layout node carries. */
    static Object modifier(Object layoutNode) {
        return ((LayoutNode) layoutNode).getModifier();
    }
}
