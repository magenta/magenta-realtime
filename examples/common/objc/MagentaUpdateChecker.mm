#import "MagentaUpdateChecker.h"

static NSString* const kReleasesURL =
    @"https://storage.googleapis.com/magenta-rt-public/magenta-rt-apps/releases.json";

/// `--releases_url=<url>` overrides kReleasesURL, for testing. file:// URLs
/// work too. Hello A2A declares it as an absl flag so its parser accepts it.
static NSString* const kReleasesURLFlag = @"--releases_url=";

static NSURL* releasesURL(void) {
    for (NSString* argument in [NSProcessInfo processInfo].arguments) {
        if (![argument hasPrefix:kReleasesURLFlag]) continue;
        NSURL* url = [NSURL URLWithString:[argument substringFromIndex:kReleasesURLFlag.length]];
        if (url) return url;
    }
    return [NSURL URLWithString:kReleasesURL];
}

static BOOL isNewer(NSString* version, NSString* than) {
    return [version compare:than options:NSNumericSearch] == NSOrderedDescending;
}

static NSString* _Nullable stringOrNil(id value) {
    return [value isKindOfClass:[NSString class]] ? value : nil;
}

/// The update to show, or nil. Releases are newest first. Anything malformed
/// counts as no update; the notes are remote text, so only strings are passed on.
static NSDictionary* _Nullable updateFromJSON(id json, NSString* current) {
    if (![json isKindOfClass:[NSDictionary class]]) return nil;
    NSArray* releases = [json[@"releases"] isKindOfClass:[NSArray class]] ? json[@"releases"] : @[];
    NSDictionary* newest = [releases.firstObject isKindOfClass:[NSDictionary class]] ? releases.firstObject : nil;
    NSString* version = stringOrNil(newest[@"version"]);
    NSString* url = stringOrNil(newest[@"url"]);
    if (!version || !isNewer(version, current) || ![url hasPrefix:@"https://"]) return nil;

    NSMutableArray<NSDictionary*>* missed = [NSMutableArray array];
    for (NSDictionary* release in releases) {
        if (![release isKindOfClass:[NSDictionary class]]) continue;
        NSString* releaseVersion = stringOrNil(release[@"version"]);
        if (!releaseVersion || !isNewer(releaseVersion, current)) continue;
        NSArray* releaseNotes = [release[@"notes"] isKindOfClass:[NSArray class]] ? release[@"notes"] : @[];
        NSMutableArray<NSString*>* notes = [NSMutableArray array];
        for (id note in releaseNotes) {
            if (stringOrNil(note)) [notes addObject:note];
        }
        [missed addObject:@{@"version": releaseVersion, @"notes": notes}];
    }
    return @{@"version": version, @"url": url, @"releases": missed};
}

static NSString* const kSkippedVersionKey = @"MagentaSkippedUpdateVersion";

static NSDictionary* _Nullable unlessSkipped(NSDictionary* _Nullable update) {
    NSString* skipped = [[NSUserDefaults standardUserDefaults] stringForKey:kSkippedVersionKey];
    if (update && skipped && !isNewer(update[@"version"], skipped)) return nil;
    return update;
}

static NSDictionary* _Nullable cached = nil;

@implementation MagentaUpdateChecker

+ (nullable NSDictionary*)currentUpdate {
    return unlessSkipped(cached);
}

+ (void)skipVersion:(NSString*)version {
    [[NSUserDefaults standardUserDefaults] setObject:version forKey:kSkippedVersionKey];
}

+ (void)checkWithCompletion:(void (^)(NSDictionary* _Nullable))completion {
    static BOOL checked = NO;
    static NSMutableArray* waiting = nil;

    dispatch_async(dispatch_get_main_queue(), ^{
        if (checked) {
            completion(unlessSkipped(cached));
            return;
        }
        if (waiting) {
            [waiting addObject:[completion copy]];
            return;
        }
        waiting = [NSMutableArray arrayWithObject:[completion copy]];

        NSString* current = [NSBundle mainBundle].infoDictionary[@"CFBundleShortVersionString"] ?: @"0";
        NSURL* url = releasesURL();
        NSURLRequest* request = [NSURLRequest requestWithURL:url
                                                 cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                             timeoutInterval:10];
        [[[NSURLSession sharedSession] dataTaskWithRequest:request
                                         completionHandler:^(NSData* data, NSURLResponse* response, NSError* error) {
            NSDictionary* update = nil;
            BOOL http = [response isKindOfClass:[NSHTTPURLResponse class]];
            NSInteger status = http ? ((NSHTTPURLResponse*)response).statusCode : 0;
            if (!error && data && (!http || status == 200)) {
                update = updateFromJSON([NSJSONSerialization JSONObjectWithData:data options:0 error:nil], current);
                NSLog(@"MagentaUpdateChecker: %@ (running %@)",
                      update ? [NSString stringWithFormat:@"update to %@", update[@"version"]] : @"no update", current);
            } else {
                NSLog(@"MagentaUpdateChecker: no update info from %@ (%@)", url,
                      error.localizedDescription ?: [NSString stringWithFormat:@"HTTP %ld", (long)status]);
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                checked = YES;
                cached = update;
                NSArray* callbacks = waiting;
                waiting = nil;
                for (void (^callback)(NSDictionary*) in callbacks) callback(unlessSkipped(update));
            });
        }] resume];
    });
}

@end
