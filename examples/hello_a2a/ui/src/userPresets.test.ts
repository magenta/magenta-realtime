import {describe, expect, it} from 'vitest';
import {
  defaultName,
  deletePreset,
  renamePreset,
  uniqueName,
} from './userPresets';

const A = [1, 2, 3];
const B = [1, 2, 4];

describe('defaultName', () => {
  it('uses the text prompt', () => {
    expect(defaultName({kind: 'text', name: 'warm rhodes'})).toBe(
      'warm rhodes',
    );
  });

  it('trims the text prompt', () => {
    expect(defaultName({kind: 'text', name: '  warm rhodes  '})).toBe(
      'warm rhodes',
    );
  });

  it("uses an audio file's name", () => {
    expect(
      defaultName({
        kind: 'audio',
        name: 'drum loop',
        filename: 'drum loop.wav',
      }),
    ).toBe('drum loop');
  });

  it('adds "copy" to a preset title', () => {
    expect(defaultName({kind: 'preset', name: 'Fugue 3', id: 'a3'})).toBe(
      'Fugue 3 copy',
    );
  });
});

describe('uniqueName', () => {
  it('keeps a name nobody has', () => {
    expect(uniqueName('Fugue 3 copy', ['Warm rhodes'])).toBe('Fugue 3 copy');
  });

  it('numbers a taken name starting at 2', () => {
    expect(uniqueName('Fugue 3 copy', ['Fugue 3 copy'])).toBe('Fugue 3 copy 2');
  });

  it('skips numbers that are also taken', () => {
    expect(uniqueName('Fugue 3 copy', ['Fugue 3 copy', 'Fugue 3 copy 2'])).toBe(
      'Fugue 3 copy 3',
    );
  });

  it('treats names differing only in case as taken', () => {
    expect(uniqueName('warm rhodes', ['Warm Rhodes'])).toBe('warm rhodes 2');
  });

  it('trims the name', () => {
    expect(uniqueName('  Warm rhodes  ', [])).toBe('Warm rhodes');
  });

  it('uses "Untitled" for an empty name', () => {
    expect(uniqueName('   ', [])).toBe('Untitled');
  });

  it('numbers "Untitled" when it is taken', () => {
    expect(uniqueName('', ['Untitled'])).toBe('Untitled 2');
  });
});

describe('renamePreset', () => {
  const presets = [
    {id: 'u1', title: 'Warm rhodes', tokens: A},
    {id: 'u2', title: 'Drum loop', tokens: B},
  ];

  it('changes the title and keeps the ID', () => {
    expect(renamePreset(presets, 'u1', 'Cold rhodes')[0]).toEqual({
      id: 'u1',
      title: 'Cold rhodes',
      tokens: A,
    });
  });

  it('numbers a title another preset has', () => {
    expect(renamePreset(presets, 'u1', 'Drum loop')[0].title).toBe(
      'Drum loop 2',
    );
  });

  it('keeps its own title without numbering it', () => {
    expect(renamePreset(presets, 'u1', 'Warm rhodes')[0].title).toBe(
      'Warm rhodes',
    );
  });

  it('allows changing only the case of its own title', () => {
    expect(renamePreset(presets, 'u1', 'Warm Rhodes')[0].title).toBe(
      'Warm Rhodes',
    );
  });

  it('uses "Untitled" for an empty title', () => {
    expect(renamePreset(presets, 'u1', '  ')[0].title).toBe('Untitled');
  });

  it('leaves the other presets alone', () => {
    expect(renamePreset(presets, 'u1', 'Cold rhodes')[1]).toBe(presets[1]);
  });

  it('changes nothing for an unknown ID', () => {
    expect(renamePreset(presets, 'nope', 'Cold rhodes')).toEqual(presets);
  });
});

describe('deletePreset', () => {
  const presets = [
    {id: 'u1', title: 'Warm rhodes', tokens: A},
    {id: 'u2', title: 'Drum loop', tokens: B},
  ];
  const mappings = {
    'preset:u1': {type: 'note' as const, channel: 0, number: 60},
    'preset:u2': {type: 'note' as const, channel: 0, number: 61},
    mirror: {type: 'cc' as const, channel: 0, number: 21},
  };

  it('removes the preset', () => {
    expect(deletePreset(presets, mappings, 'u1').presets).toEqual([presets[1]]);
  });

  it("removes the preset's MIDI mapping", () => {
    expect(deletePreset(presets, mappings, 'u1').mappings).toEqual({
      'preset:u2': mappings['preset:u2'],
      mirror: mappings.mirror,
    });
  });

  it('changes nothing for an unknown ID', () => {
    expect(deletePreset(presets, mappings, 'nope')).toEqual({
      presets,
      mappings,
    });
  });
});
