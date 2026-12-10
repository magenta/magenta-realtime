import {type UserConfig} from 'vite';
import react from '@vitejs/plugin-react-swc';
import {viteSingleFile} from 'vite-plugin-singlefile';
import {execSync} from 'child_process';
import {readFileSync} from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const commitHash = (() => {
  try {
    return execSync('git rev-parse --short HEAD').toString().trim();
  } catch {
    return 'unknown';
  }
})();

const appVersion = (() => {
  try {
    const cmake = readFileSync(
      path.resolve(__dirname, '../../../CMakeLists.txt'),
      'utf8',
    );
    return cmake.match(/set\(MAGENTART_VERSION "([^"]+)"\)/)?.[1] ?? 'unknown';
  } catch {
    return 'unknown';
  }
})();

export const baseViteConfig: UserConfig = {
  define: {
    __APP_VERSION__: JSON.stringify(appVersion),
    __COMMIT_HASH__: JSON.stringify(commitHash),
  },
  base: './',
  server: {
    host: '127.0.0.1',
    fs: {
      allow: ['..'],
    },
  },
  plugins: [react(), viteSingleFile()],
  resolve: {
    alias: {
      '@': '/src',
      '@magenta-rt/common': path.resolve(__dirname, 'index.ts'),
    },
  },
};
