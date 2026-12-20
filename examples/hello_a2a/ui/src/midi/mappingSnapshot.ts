import type {MidiEvent, MidiMapping} from '../ipc';

type Mappings = Record<string, MidiMapping>;

type Snapshot = {
  mappings: Mappings;
  mappingsProp: Mappings;
  pendingMappings: Mappings[];
};

/** Retain the newest local mapping even while earlier writes are rendering. */
export function recordMappingSnapshot(latest: Snapshot, next: Mappings): void {
  latest.mappings = next;
  latest.pendingMappings.push(next);
}

/** Ignore an intermediate local snapshot that predates a newer local write. */
export function syncMappingSnapshot(
  latest: Snapshot,
  incoming: Mappings,
): void {
  if (latest.mappingsProp === incoming) return;
  latest.mappingsProp = incoming;
  const index = latest.pendingMappings.indexOf(incoming);
  if (index >= 0) {
    latest.pendingMappings.splice(0, index + 1);
    if (latest.pendingMappings.length) return;
  } else {
    latest.pendingMappings = [];
  }
  latest.mappings = incoming;
}

/** Omit unknown fields: WebKit can bridge undefined to non-plist null. */
export function mappingFromEvent(
  event: MidiEvent,
  mode?: MidiMapping['mode'],
  previous?: MidiMapping,
): MidiMapping {
  return {
    type: event.type,
    channel: event.channel,
    number: event.number,
    ...(event.source === undefined ? {} : {source: event.source}),
    ...(mode === undefined ? {} : {mode}),
    ...(previous?.feedbackRoutes &&
    previous.type === event.type &&
    previous.channel === event.channel &&
    previous.number === event.number &&
    (previous.source === undefined || previous.source === event.source)
      ? {feedbackRoutes: previous.feedbackRoutes}
      : {}),
  };
}
