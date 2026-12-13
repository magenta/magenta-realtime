#pragma once
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

@class MagentaBaseWebView;

/// Engine-agnostic view controller hosting a Magenta UI in a WKWebView:
/// dev-server detection, the `auHost` script message channel, state push to
/// React via `window.updateState`, and a 25 Hz tick for polling.
///
/// Apps built on `magentart::core::RealtimeRunner` should subclass
/// `MagentaBaseAppController` instead. Subclass this directly only when the app
/// drives a different engine.
@interface MagentaWebHostController : NSViewController <WKScriptMessageHandler, WKNavigationDelegate>

@property (nonatomic, strong, readonly) MagentaBaseWebView* webView;

@property (nonatomic, assign) int devServerPort;
@property (nonatomic, copy) NSString* uiDirectoryName;
@property (nonatomic, copy) NSString* appKeyPrefix;
@property (nonatomic, assign) NSSize initialViewSize;
@property (nonatomic, copy) NSString* hostMode;

/// Keeps `tick` running while the view is hidden, and before it first shows:
/// for hosts whose work goes on without a window, as a plugin's does while
/// its UI is closed. NO by default.
@property (nonatomic, assign) BOOL tickWhileHidden;

/// Given to the UI before its scripts run, as `window.__INITIAL_STATE__`:
/// state its first render needs, which a push only brings after that render.
/// Must be JSON serializable. Nil, the default, gives none.
@property (nonatomic, copy) NSDictionary* initialUIState;

/// Serializes `state` to JSON and passes it to `window.updateState` in the UI.
- (void)sendStateUpdate:(NSDictionary*)state;

/// Passes a one-shot event to `window.handleNativeEvent({name, value})` in
/// the UI. Unlike state, events aren't merged or kept. `value` must be JSON
/// serializable; nil sends null.
- (void)sendEvent:(NSString*)name value:(id)value;

// ─── Subclass Customization Hooks ────────────────────────────────────────────

/// Called when an unhandled script message is received from JS. Return YES if handled.
/// App-level subclasses override this; it runs before any built-in handling.
- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body;

/// Built-in message handling, run after `handleScriptMessage:` declines.
/// Intermediate layers (e.g. `MagentaBaseAppController`) override this and call
/// super for types they don't handle. The host handles `log` and `uiReady`.
- (void)handleBuiltInScriptMessage:(NSString*)type body:(NSDictionary*)body;

/// Called on the main queue once the UI posts `uiReady`.
- (void)uiDidBecomeReady;

/// Called at 25 Hz while the view is visible (always, with `tickWhileHidden`).
- (void)tick;

@end
