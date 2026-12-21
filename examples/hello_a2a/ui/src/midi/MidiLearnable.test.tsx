import {renderToStaticMarkup} from 'react-dom/server';
import {describe, expect, it, vi} from 'vitest';
import {MidiLearnable} from './MidiLearnable';
import {MidiLearnProvider, type MidiLearn} from './useMidiLearn';

const base: MidiLearn = {
  learning: true,
  setLearning: vi.fn(),
  selected: 'temperature',
  select: vi.fn(),
  setMode: vi.fn(),
  removeMapping: vi.fn(),
  detecting: false,
  mappings: {
    temperature: {type: 'cc', channel: 0, number: 39, mode: 'relative'},
  },
};
function render(midi: MidiLearn) {
  return renderToStaticMarkup(
    <MidiLearnProvider value={midi}>
      <MidiLearnable id="temperature">
        <span>Temperature</span>
      </MidiLearnable>
    </MidiLearnProvider>,
  );
}
describe('MIDI mapping badge', () => {
  it('puts a labelled relative control beside the CC number', () => {
    const html = render(base);
    expect(html).toContain('CC 39');
    expect(html).toContain('MIDI mode: relative');
    expect(html).toContain('>R</button>');
  });
  it('shows a labelled spinner alongside the incoming message while detecting', () => {
    const html = render({
      ...base,
      detecting: true,
      detectionEvent: {type: 'cc', channel: 0, number: 39, value: 65},
    });
    expect(html).toContain('CC 39');
    expect(html).toContain('Detecting MIDI mode');
    expect(html).not.toContain('>R</button>');
  });
});
