#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Checks the published releases.json (examples/releases.json) for a release
/// newer than this build.
@interface MagentaUpdateChecker : NSObject

/// Calls back on the main queue with `{version, url, releases}` for the newest
/// release, where `releases` lists every release newer than this build as
/// `{version, notes}`, newest first; or nil when this build is current or the
/// check fails or the newest release was skipped. Fetches once per launch.
+ (void)checkWithCompletion:(void (^)(NSDictionary* _Nullable update))completion;

/// The update the last check found, unless it was skipped. Main queue only.
+ (nullable NSDictionary*)currentUpdate;

/// Stops reporting updates up to and including `version`.
+ (void)skipVersion:(NSString*)version;

@end

NS_ASSUME_NONNULL_END
