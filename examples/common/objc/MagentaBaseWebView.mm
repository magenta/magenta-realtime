// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#import "MagentaBaseWebView.h"

@implementation MagentaBaseWebView

- (BOOL)performKeyEquivalent:(NSEvent *)event {
    if ([event modifierFlags] & NSEventModifierFlagCommand) {
        NSString *chars = [event charactersIgnoringModifiers];
        if ([chars isEqualToString:@"c"]) {
            [NSApp sendAction:@selector(copy:) to:nil from:self];
            return YES;
        } else if ([chars isEqualToString:@"v"]) {
            [NSApp sendAction:@selector(paste:) to:nil from:self];
            return YES;
        } else if ([chars isEqualToString:@"a"]) {
            [NSApp sendAction:@selector(selectAll:) to:nil from:self];
            return YES;
        } else if ([chars isEqualToString:@"x"]) {
            [NSApp sendAction:@selector(cut:) to:nil from:self];
            return YES;
        } else if ([chars isEqualToString:@"z"]) {
            if ([event modifierFlags] & NSEventModifierFlagShift) {
                [NSApp sendAction:@selector(redo:) to:nil from:self];
            } else {
                [NSApp sendAction:@selector(undo:) to:nil from:self];
            }
            return YES;
        }
    }
    return [super performKeyEquivalent:event];
}

@end

