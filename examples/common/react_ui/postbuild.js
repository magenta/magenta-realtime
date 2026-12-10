// Post-build step shared by the singlefile UIs: makes dist/index.html loadable
// from a file:// URL inside WKWebView. Run from the UI package directory.
import fs from 'fs';
import path from 'path';
import process from 'process';

const indexPath = path.join(process.cwd(), 'dist', 'index.html');
let html = fs.readFileSync(indexPath, 'utf8');

// Remove crossorigin attribute and type="module" which break file:// protocols
html = html.replace(/<script type="module" crossorigin>/g, '<script>');
html = html.replace(/<script type="module" crossorigin src=/g, '<script src=');
html = html.replace(/<script type="module">/g, '<script>');
html = html.replace(/ crossorigin/g, '');

// The singlefile plugin puts the <script> in the <head>. We must move it to the end of <body>
// since inline scripts can't use 'defer' and it needs document.body to exist.
const scriptMatch = html.match(/(<script>[\s\S]*?<\/script>)/);
if (scriptMatch) {
  html = html.replace(scriptMatch[0], '');
  html = html.replace('</body>', () => scriptMatch[0] + '\n  </body>');
}

fs.writeFileSync(indexPath, html);
process.stdout.write(`Post-build: Processed ${indexPath}\n`);
