// The public site consists only of these standalone HTML pages.
import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';

const pages = new Map([
  ['index.html', 'site_index.html'],
  ['3d.html', 'katnet_3d_cinema_interactive.html'],
  ['geometry.html', 'katnet_geometry_playground.html'],
  ['phantom.html', 'katnet_gaussian_phantom.html'],
]);

mkdirSync('dist', { recursive: true });
for (const entry of readdirSync('dist', { withFileTypes: true })) {
  if (!entry.isFile() || !pages.has(entry.name)) {
    throw new Error(`Unexpected file in site output: ${entry.name}`);
  }
}
for (const [target, source] of pages) {
  copyFileSync(`docs/${source}`, `dist/${target}`);
}
