import {defineConfig, mergeConfig} from 'vite';
import path from 'path';
import {fileURLToPath} from 'url';
import svgr from 'vite-plugin-svgr';
import {baseViteConfig} from '../../common/react_ui/vite.base';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig(({command}) =>
  mergeConfig(baseViteConfig, {
    server: {
      port: 62420,
    },
    plugins: [svgr({svgrOptions: {jsxRuntime: 'automatic'}})],
    resolve: {
      alias: {
        ...(command !== 'build' && {
          fonts: path.resolve(__dirname, '../resources/fonts/'),
        }),
      },
    },
  }),
);
