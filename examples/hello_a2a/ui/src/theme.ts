import {magentaTheme} from '@magenta-rt/common';
import {createTheme} from '@mui/material/styles';

export const a2aTheme = createTheme(magentaTheme, {
  components: {
    MuiTooltip: {
      defaultProps: {
        slotProps: {
          popper: {
            popperOptions: {
              modifiers: [{name: 'offset', options: {offset: [0, -2]}}],
            },
          },
        },
      },
      styleOverrides: {
        tooltip: {
          backgroundColor: 'var(--tooltip-bg, var(--a2a-gray-600))',
          color: '#eee',
          maxWidth: 'var(--tooltip-max-width, 300px)',
          // The shared theme's 10px 12px, overridable per tooltip.
          padding: 'var(--tooltip-pad-y, 10px) var(--tooltip-pad-x, 12px)',
          WebkitFontSmoothing: 'antialiased',
        },
        arrow: {color: 'var(--tooltip-bg, var(--a2a-gray-600))'},
      },
    },
  },
});
