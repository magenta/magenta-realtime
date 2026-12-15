// Hello A2A — main entry point and AppDelegate.
//
// Owns the HelloA2aProcessor; HelloA2aController hosts the UI and drives
// everything else (audio I/O, model loading, calibration).

#import <Cocoa/Cocoa.h>
#import "HelloA2aAudioIO.h"
#import "HelloA2aController.h"
#include "HelloA2aProcessor.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/usage.h"
#include <iostream>

// Unset flags leave the app's own values alone. Settings go through the same
// paths as their UI controls, so they're saved exactly as if set there.
ABSL_FLAG(std::string, input_file, "", "Input audio file to use instead of the microphone.");
ABSL_FLAG(std::optional<float>, temperature, std::nullopt, "Sampling temperature.");
ABSL_FLAG(std::optional<int>, top_k, std::nullopt, "Top-k sampling.");
ABSL_FLAG(std::optional<float>, cfg_musiccoca, std::nullopt, "Style (MusicCoCa) CFG scale.");
ABSL_FLAG(std::optional<float>, cfg_audio, std::nullopt, "Input (audio) CFG scale.");
ABSL_FLAG(std::optional<float>, io_offset_frames, std::nullopt, "I/O offset, in frames.");
ABSL_FLAG(std::optional<int>, virtual_capacity, std::nullopt, "Playback cushion, in samples.");
ABSL_FLAG(std::optional<float>, loopback_gain, std::nullopt, "Audio loopback gain.");
ABSL_FLAG(std::optional<bool>, loopback_tokens, std::nullopt, "Loop back SpectroStream tokens instead of audio.");
ABSL_FLAG(std::optional<bool>, cfg, std::nullopt, "Force CFG on or off, overriding model metadata.");
ABSL_FLAG(std::optional<bool>, distilled, std::nullopt, "Force distilled mode, overriding model metadata.");
ABSL_FLAG(std::optional<bool>, dad_alpha, std::nullopt, "Force DAD alpha, overriding model metadata.");
// HelloA2aController reads this from the process arguments itself.
ABSL_FLAG(bool, skip_model_load, false, "Don't load a model at launch.");
// MagentaUpdateChecker reads this from the process arguments itself.
ABSL_FLAG(std::string, releases_url, "", "Where to check for a newer release (releases.json); file:// works too.");

@interface AppDelegate : NSObject <NSApplicationDelegate>
- (instancetype)initWithLaunchOptions:(const HelloA2aLaunchOptions&)launchOptions;
@end

@implementation AppDelegate {
    hello_a2a::HelloA2aProcessor _processor;
    HelloA2aLaunchOptions _launchOptions;
    HelloA2aController* _controller;
    NSWindow* _window;
}

- (instancetype)initWithLaunchOptions:(const HelloA2aLaunchOptions&)launchOptions {
    if (self = [super init]) _launchOptions = launchOptions;
    return self;
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    HelloA2aAudioIO* audioIO = [[HelloA2aAudioIO alloc] initWithProcessor:&_processor];
    _controller = [[HelloA2aController alloc] initWithProcessor:&_processor
                                                        audioIO:audioIO
                                                  launchOptions:_launchOptions];

    [self setupMenuBar];

    _window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1200, 750)
                                          styleMask:NSWindowStyleMaskTitled |
                                                    NSWindowStyleMaskClosable |
                                                    NSWindowStyleMaskMiniaturizable |
                                                    NSWindowStyleMaskResizable
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title = @"MRT3 - Hello A2A";
    _window.minSize = NSMakeSize(978, 605);
    _window.contentViewController = _controller;
    [_window center];
    [_window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)setupMenuBar {
    NSMenu* menuBar = [[NSMenu alloc] init];

    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    NSMenu* appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"About MRT3 - Hello A2A" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit MRT3 - Hello A2A" action:@selector(terminate:) keyEquivalent:@"q"];
    appMenuItem.submenu = appMenu;
    [menuBar addItem:appMenuItem];

    // Edit menu (for copy/paste to work in WebView text fields)
    NSMenuItem* editMenuItem = [[NSMenuItem alloc] init];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editMenuItem.submenu = editMenu;
    [menuBar addItem:editMenuItem];

    NSMenuItem* viewMenuItem = [[NSMenuItem alloc] init];
    NSMenu* viewMenu = [[NSMenu alloc] initWithTitle:@"View"];
    NSMenuItem* devDrawer = [viewMenu addItemWithTitle:@"Developer Drawer"
                                                action:@selector(toggleDevDrawer:)
                                         keyEquivalent:@"D"];
    devDrawer.target = _controller;
    viewMenuItem.submenu = viewMenu;
    [menuBar addItem:viewMenuItem];

    [NSApp setMainMenu:menuBar];
}

- (void)applicationWillTerminate:(NSNotification*)notification {
    [_controller shutdown];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}

- (BOOL)applicationSupportsSecureRestorableState:(NSApplication*)app {
    return YES;
}

@end

int main(int argc, char* argv[]) {
    absl::SetProgramUsageMessage("hello_a2a [flags] [<model_dir> <audio_encoder.mlxfn>]");
    std::vector<char*> positional = absl::ParseCommandLine(argc, argv);

    HelloA2aLaunchOptions options;
    if (positional.size() == 3) {
        options.model_dir = positional[1];
        options.audio_encoder_path = positional[2];
    } else if (positional.size() != 1) {
        std::cerr << "Usage: " << absl::ProgramUsageMessage() << std::endl;
        return 1;
    }
    options.input_file = absl::GetFlag(FLAGS_input_file);
    options.temperature = absl::GetFlag(FLAGS_temperature);
    options.top_k = absl::GetFlag(FLAGS_top_k);
    options.cfg_musiccoca = absl::GetFlag(FLAGS_cfg_musiccoca);
    options.cfg_audio = absl::GetFlag(FLAGS_cfg_audio);
    options.io_offset_frames = absl::GetFlag(FLAGS_io_offset_frames);
    options.virtual_capacity = absl::GetFlag(FLAGS_virtual_capacity);
    options.loopback_gain = absl::GetFlag(FLAGS_loopback_gain);
    options.loopback_tokens = absl::GetFlag(FLAGS_loopback_tokens);
    options.cfg = absl::GetFlag(FLAGS_cfg);
    options.distilled = absl::GetFlag(FLAGS_distilled);
    options.dad_alpha = absl::GetFlag(FLAGS_dad_alpha);

    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppDelegate* delegate = [[AppDelegate alloc] initWithLaunchOptions:options];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
