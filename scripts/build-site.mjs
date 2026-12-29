// Only the listed pages, share cover and matched display images may reach the site.
import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';

const siteFiles = new Map([
  ['index.html', 'site_index.html'],
  ['og-cover.png', 'assets/katnet-og-cover.png'],
  ['3d.html', 'katnet_3d_cinema_interactive.html'],
  ['gallery.html', 'katnet_reconstruction_gallery.html'],
  ['geometry.html', 'katnet_geometry_playground.html'],
  ['phantom.html', 'katnet_gaussian_phantom.html'],
]);

const solvers = ['cgls', 'sirt', 'pwls'];
const methods = ['ref', 'kat', 'ssrb', 'fdk', 'wfbp',
  ...solvers.flatMap(s => [s + '-diffct', s + '-ctorch'])];
const images = new Set([
  ...methods.flatMap(m => ['soft-' + m + '.png', 'lung-' + m + '.png']),
  ...solvers.flatMap(s => ['d4-' + s + '.png', 'd100-' + s + '.png']),
]);

mkdirSync('dist', { recursive: true });
for (const entry of readdirSync('dist', { withFileTypes: true })) {
  if (entry.isDirectory() && entry.name === 'gallery-assets') continue;
  if (!entry.isFile() || !siteFiles.has(entry.name)) {
    throw new Error('Unexpected file in site output: ' + entry.name);
  }
}
mkdirSync('dist/gallery-assets', { recursive: true });
for (const entry of readdirSync('dist/gallery-assets', { withFileTypes: true })) {
  if (!entry.isFile() || !images.has(entry.name)) {
    throw new Error('Unexpected file in gallery output: ' + entry.name);
  }
}
for (const [target, source] of siteFiles) {
  copyFileSync('docs/' + source, 'dist/' + target);
}
for (const file of images) {
  copyFileSync('docs/gallery-assets/' + file, 'dist/gallery-assets/' + file);
}
