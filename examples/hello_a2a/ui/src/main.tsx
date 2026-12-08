import './index.css';

import {ThemeProvider} from '@mui/material/styles';
import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import App from './App.tsx';
import {a2aTheme} from './theme';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ThemeProvider theme={a2aTheme}>
      <App />
    </ThemeProvider>
  </StrictMode>,
);
