import {describe, expect, it} from 'vitest';
import type {MidiMapping} from '../ipc';
import {
  mappingFromEvent,
  recordMappingSnapshot,
  syncMappingSnapshot,
} from './mappingSnapshot';

describe('mapping snapshots', () => {
  it('keeps an optimistic relative mapping across unrelated renders', () => {
    const old: Record<string, MidiMapping> = {};
    const tracker = {mappings: old, mappingsProp: old, pendingMappings: []};
    const relative: Record<string, MidiMapping> = {
      temperature: {type: 'cc', channel: 0, number: 39, mode: 'relative'},
    };
    recordMappingSnapshot(tracker, relative);
    syncMappingSnapshot(tracker, old);
    expect(tracker.mappings).toBe(relative);
    const ownerUpdate = relative;
    syncMappingSnapshot(tracker, ownerUpdate);
    expect(tracker.mappings).toBe(ownerUpdate);
  });
  it('keeps an optimistic source binding across an unrelated render', () => {
    const old: Record<string, MidiMapping> = {
      mirror: {type: 'cc', channel: 0, number: 16},
    };
    const tracker = {mappings: old, mappingsProp: old, pendingMappings: []};
    const bound = {mirror: {...old.mirror, source: 123}};
    recordMappingSnapshot(tracker, bound);
    syncMappingSnapshot(tracker, old);
    expect(tracker.mappings.mirror.source).toBe(123);
  });
  it('does not lose a later write when an intermediate render arrives', () => {
    const old: Record<string, MidiMapping> = {};
    const tracker = {mappings: old, mappingsProp: old, pendingMappings: []};
    const first: Record<string, MidiMapping> = {
      temperature: {type: 'cc', channel: 0, number: 40},
    };
    const second: Record<string, MidiMapping> = {
      ...first,
      style: {type: 'cc', channel: 0, number: 44},
    };
    recordMappingSnapshot(tracker, first);
    recordMappingSnapshot(tracker, second);
    syncMappingSnapshot(tracker, first);
    expect(tracker.mappings).toBe(second);
    syncMappingSnapshot(tracker, second);
    expect(tracker.mappings).toBe(second);
  });
  it('omits absent source and mode rather than passing undefined to native', () => {
    const event = {type: 'cc' as const, channel: 0, number: 39, value: 65};
    const mapping = mappingFromEvent(event, 'relative');
    expect(mapping).toEqual({
      type: 'cc',
      channel: 0,
      number: 39,
      mode: 'relative',
    });
    expect('source' in mapping).toBe(false);
    expect('mode' in mappingFromEvent(event)).toBe(false);
    expect(mappingFromEvent({...event, source: 123}).source).toBe(123);
  });
  it('preserves explicit feedback routes only for the same or legacy source', () => {
    const routes = [{channel: 2, number: 36, on: 47, off: 24}];
    const old: MidiMapping = {
      type: 'cc',
      channel: 1,
      number: 20,
      source: 42,
      feedbackRoutes: routes,
    };
    const event = {
      type: 'cc' as const,
      channel: 1,
      number: 20,
      source: 42,
      value: 127,
    };
    expect(mappingFromEvent(event, undefined, old).feedbackRoutes).toEqual(
      routes,
    );
    expect(
      mappingFromEvent({...event, source: 99}, undefined, old).feedbackRoutes,
    ).toBeUndefined();
    expect(
      mappingFromEvent(event, undefined, {...old, source: undefined})
        .feedbackRoutes,
    ).toEqual(routes);
  });
});
