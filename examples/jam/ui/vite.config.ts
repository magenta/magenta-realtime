import {defineConfig, mergeConfig} from 'vite';
import {baseViteConfig} from '../../common/react_ui/vite.base';

export default defineConfig(
  mergeConfig(baseViteConfig, {
    server: {
      port: 62421,
    },
  }),
);
