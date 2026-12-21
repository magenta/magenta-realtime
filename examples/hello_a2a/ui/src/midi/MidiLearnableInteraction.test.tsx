import {beforeEach, expect, it, vi} from 'vitest';

const mock = vi.hoisted(() => ({select: vi.fn()}));
vi.mock('./useMidiLearn', () => ({
  LEARNABLE_ATTR: 'data-midi-learnable',
  useMidiLearn: () => ({
    learning: true,
    selected: undefined,
    detecting: false,
    mappings: {},
    select: mock.select,
  }),
}));
import {MidiLearnable} from './MidiLearnable';

beforeEach(() => {
  mock.select.mockReset();
  vi.stubGlobal('Element', class {});
});
it('arms once on pointer down without re-arming on mouse release', () => {
  const element = MidiLearnable({id: 'temperature', children: 'Temperature'});
  const event = {
    target: {},
    stopPropagation: vi.fn(),
    preventDefault: vi.fn(),
    detail: 1,
  };
  element.props.onPointerDownCapture(event);
  element.props.onClickCapture(event);
  expect(mock.select).toHaveBeenCalledTimes(1);
  expect(mock.select).toHaveBeenCalledWith('temperature');
});
it('allows click activation without a pointer event', () => {
  const element = MidiLearnable({id: 'temperature', children: 'Temperature'});
  element.props.onClickCapture({
    target: {},
    stopPropagation: vi.fn(),
    preventDefault: vi.fn(),
    detail: 0,
  });
  expect(mock.select).toHaveBeenCalledWith('temperature');
});
