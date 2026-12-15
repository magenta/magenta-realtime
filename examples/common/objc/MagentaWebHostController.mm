#import "MagentaWebHostController.h"
#import "MagentaBaseWebView.h"
#import "MagentaDevServerProbe.h"
#import "MagentaUpdateChecker.h"

@implementation MagentaWebHostController {
    MagentaBaseWebView* _webView;
    NSTimer* _tickTimer;
}

- (void)setupHostDefaults {
    _initialViewSize = NSMakeSize(700, 505);
    _appKeyPrefix = @"MagentaRT";
    _uiDirectoryName = @"ui";
    _devServerPort = 0;
}

- (instancetype)initWithNibName:(NSNibName)nibNameOrNil bundle:(NSBundle *)nibBundleOrNil {
    if (self = [super initWithNibName:nibNameOrNil bundle:nibBundleOrNil]) {
        [self setupHostDefaults];
    }
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if (self = [super initWithCoder:coder]) {
        [self setupHostDefaults];
    }
    return self;
}

- (instancetype)init {
    return [self initWithNibName:nil bundle:nil];
}

- (MagentaBaseWebView*)webView {
    return _webView;
}

// ─── View lifecycle ──────────────────────────────────────────────────────────

- (void)loadView {
    NSView* view = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, self.initialViewSize.width, self.initialViewSize.height)];
    view.wantsLayer = YES;
    view.layer.backgroundColor = [NSColor colorWithRed:0.125 green:0.129 blue:0.141 alpha:1.0].CGColor;
    self.view = view;
}

- (void)viewDidAppear {
    [super viewDidAppear];

    if (!_webView) {
        WKWebViewConfiguration* config = [[WKWebViewConfiguration alloc] init];
        [config.preferences setValue:@YES forKey:@"developerExtrasEnabled"];
        [config.preferences setValue:@YES forKey:@"allowFileAccessFromFileURLs"];
        @try { [config setValue:@YES forKey:@"allowUniversalAccessFromFileURLs"]; } @catch (NSException *e) { }

        NSString *js = [NSString stringWithFormat:
            @"window.__HOST_MODE__ = '%@';"
            @"window.onerror = function(msg, url, line, col, error) { window.webkit.messageHandlers.auHost.postMessage({type:'log', value:'JS Error: '+msg+ ' @ line '+line}); };"
            @"var origLog = console.log; console.log = function(msg) { window.webkit.messageHandlers.auHost.postMessage({type:'log', value:''+msg}); origLog(msg); };",
            self.hostMode ?: @"standalone"];
        if (self.initialUIState) {
            NSData* json = [NSJSONSerialization dataWithJSONObject:self.initialUIState options:0 error:nil];
            if (json) {
                js = [js stringByAppendingFormat:@"window.__INITIAL_STATE__ = %@;",
                                                 [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding]];
            }
        }
        WKUserScript *script = [[WKUserScript alloc] initWithSource:js injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:YES];
        [config.userContentController addUserScript:script];
        [config.userContentController addScriptMessageHandler:self name:@"auHost"];

        _webView = [[MagentaBaseWebView alloc] initWithFrame:self.view.bounds configuration:config];
        _webView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        _webView.navigationDelegate = self;
        [_webView setValue:@(NO) forKey:@"drawsBackground"];
        [self.view addSubview:_webView];

        if (self.devServerPort > 0 && MagentaIsDevServerRunning(self.devServerPort)) {
            NSLog(@"%@: Vite dev server detected on port %d — loading with HMR", self.appKeyPrefix, self.devServerPort);
            [_webView loadRequest:[NSURLRequest requestWithURL:
                [NSURL URLWithString:[NSString stringWithFormat:@"http://localhost:%d", self.devServerPort]]]];
        } else {
            NSBundle* bundle = [NSBundle bundleForClass:[self class]];
            NSString* uiPath = [bundle pathForResource:@"index" ofType:@"html" inDirectory:self.uiDirectoryName];
            if (uiPath) {
                NSURL* url = [NSURL fileURLWithPath:uiPath];
                [_webView loadFileURL:url allowingReadAccessToURL:[url URLByDeletingLastPathComponent]];
            } else {
                NSLog(@"%@: %@/index.html not found in bundle", self.appKeyPrefix, self.uiDirectoryName);
            }
        }
    }

    [self startTicking];
}

- (void)viewDidDisappear {
    [super viewDidDisappear];
    if (!self.tickWhileHidden) [self stopTicking];
    if (_webView) {
        [_webView.configuration.userContentController removeScriptMessageHandlerForName:@"auHost"];
        [_webView removeFromSuperview];
        _webView = nil;
    }
}

- (void)dealloc {
    [_tickTimer invalidate];
}

// ─── Tick ────────────────────────────────────────────────────────────────────

- (void)setTickWhileHidden:(BOOL)tickWhileHidden {
    _tickWhileHidden = tickWhileHidden;
    if (tickWhileHidden) {
        [self startTicking];
    } else if (!_webView) {
        [self stopTicking];
    }
}

- (void)startTicking {
    if (_tickTimer) return;
    __weak MagentaWebHostController* weakSelf = self;
    _tickTimer = [NSTimer scheduledTimerWithTimeInterval:1.0/25.0
                                                 repeats:YES
                                                   block:^(NSTimer* _Nonnull timer) {
        MagentaWebHostController* strongSelf = weakSelf;
        if (strongSelf) {
            [strongSelf tick];
        } else {
            [timer invalidate];
        }
    }];
}

- (void)stopTicking {
    [_tickTimer invalidate];
    _tickTimer = nil;
}

// ─── State Push to React ─────────────────────────────────────────────────────

- (void)sendStateUpdate:(NSDictionary*)state {
    if (!_webView) return;
    NSError* error = nil;
    NSData* jsonData = [NSJSONSerialization dataWithJSONObject:state options:0 error:&error];
    if (error || !jsonData) return;
    NSString* jsonString = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
    NSString* script = [NSString stringWithFormat:@"if (window.updateState) { window.updateState(%@); }", jsonString];
    [_webView evaluateJavaScript:script completionHandler:nil];
}

- (void)sendEvent:(NSString*)name value:(id)value {
    if (!_webView) return;
    NSError* error = nil;
    NSData* jsonData = [NSJSONSerialization dataWithJSONObject:@{@"name": name, @"value": value ?: [NSNull null]}
                                                       options:0
                                                         error:&error];
    if (error || !jsonData) return;
    NSString* jsonString = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
    NSString* script = [NSString stringWithFormat:@"if (window.handleNativeEvent) { window.handleNativeEvent(%@); }", jsonString];
    [_webView evaluateJavaScript:script completionHandler:nil];
}

// ─── Navigation Delegate ─────────────────────────────────────────────────────

- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    NSLog(@"%@: WKWebView loaded", self.appKeyPrefix);
}

// ─── Script Message Handler ──────────────────────────────────────────────────

- (void)userContentController:(WKUserContentController *)userContentController didReceiveScriptMessage:(WKScriptMessage *)message {
    if (![message.name isEqualToString:@"auHost"] || ![message.body isKindOfClass:[NSDictionary class]]) return;
    NSDictionary* body = message.body;
    NSString* type = body[@"type"];

    if ([self handleScriptMessage:type body:body]) {
        return;
    }
    [self handleBuiltInScriptMessage:type body:body];
}

- (void)handleBuiltInScriptMessage:(NSString*)type body:(NSDictionary*)body {
    if ([type isEqualToString:@"log"]) {
        NSString* val = body[@"value"];
        if (val) NSLog(@"%@ UI: %@", self.appKeyPrefix, val);
    }
    else if ([type isEqualToString:@"uiReady"]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [self uiDidBecomeReady];
        });
    }
    else if ([type isEqualToString:@"openUpdateDownload"]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            NSString* link = [MagentaUpdateChecker currentUpdate][@"url"];
            NSURL* url = link ? [NSURL URLWithString:link] : nil;
            if (url) [[NSWorkspace sharedWorkspace] openURL:url];
        });
    }
    else if ([type isEqualToString:@"skipUpdate"]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            NSString* version = [MagentaUpdateChecker currentUpdate][@"version"];
            if (version) [MagentaUpdateChecker skipVersion:version];
        });
    }
}

// ─── Subclass Extension Hooks ────────────────────────────────────────────────

- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body {
    return NO;
}

- (void)uiDidBecomeReady {
}

- (void)tick {
}

@end
