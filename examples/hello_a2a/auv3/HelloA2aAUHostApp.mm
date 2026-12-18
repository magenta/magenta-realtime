#import <Cocoa/Cocoa.h>

/// Opening the app registers the AUv3 extension it contains; it then just
/// says so.
@interface AppDelegate : NSObject <NSApplicationDelegate>
@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    NSAlert* alert = [[NSAlert alloc] init];
    alert.messageText = @"MRT3 - Hello A2A Audio Unit";
    alert.informativeText =
        @"The MRT3 - Hello A2A AUv3 extension is now registered.\n"
        @"It appears as an audio effect (Google: MRT3 - Hello A2A) in Logic Pro, "
        @"GarageBand, Ableton Live and other AUv3 hosts.";
    [alert addButtonWithTitle:@"OK"];
    [alert runModal];
    [NSApp terminate:nil];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}

@end

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        AppDelegate* delegate = [[AppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
