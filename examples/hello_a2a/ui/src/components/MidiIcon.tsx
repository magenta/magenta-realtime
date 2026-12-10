import SvgIcon, {type SvgIconProps} from '@mui/material/SvgIcon';

/** A MIDI 5-pin DIN connector, sized and colored like the Material icons. The
   viewBox is zoomed in 10% so it reads as large as the Material glyphs. */
export function MidiIcon(props: SvgIconProps) {
  return (
    <SvgIcon viewBox="1.09 1.09 21.82 21.82" {...props}>
      <g fill="none" stroke="currentColor" strokeWidth={1.6}>
        <circle cx={12} cy={12} r={8.5} />
        <path d="M12 20.2V17.1" strokeLinecap="round" />
      </g>
      <circle cx={6.6} cy={12} r={1.15} />
      <circle cx={8.18} cy={8.18} r={1.15} />
      <circle cx={12} cy={6.6} r={1.15} />
      <circle cx={15.82} cy={8.18} r={1.15} />
      <circle cx={17.4} cy={12} r={1.15} />
    </SvgIcon>
  );
}
