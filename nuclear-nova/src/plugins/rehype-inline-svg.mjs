import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

/**
 * Inline SVG diagrams at build time.
 *
 * An `<img data-inline-svg src="/diagrams/x.svg" alt="…">` in a post is replaced by the file's
 * `<svg>`, so the diagram inherits the page's fonts and theme tokens (see src/styles/diagram.css).
 * An SVG loaded through a plain <img> is an isolated document and can do neither.
 */
const tagPattern = /<img\b[^>]*\bdata-inline-svg\b[^>]*>/g;
const attribute = (tag, name) => new RegExp(`\\b${name}="([^"]*)"`).exec(tag)?.[1];

function inlineSvg(tag) {
  const src = attribute(tag, 'src');
  if (!src?.startsWith('/') || !src.endsWith('.svg') || src.includes('..')) {
    throw new Error(`data-inline-svg needs a site-relative .svg path, got: ${src}`);
  }
  const file = readFileSync(resolve(process.cwd(), 'public', src.slice(1)), 'utf8');
  const start = file.indexOf('<svg');
  if (start === -1) throw new Error(`No <svg> element in ${src}`);
  const alt = attribute(tag, 'alt') ?? '';
  const classes = ['dg', attribute(tag, 'class')].filter(Boolean).join(' ');
  // The alt text becomes the accessible name; an empty alt marks the copy as decorative.
  const a11y = alt ? `role="img" aria-label="${alt}"` : 'aria-hidden="true"';
  return file.slice(start).trim().replace(/^<svg\b/, `<svg class="${classes}" ${a11y}`);
}

export default function rehypeInlineSvg() {
  return (tree) => {
    (function walk(node) {
      // Authored HTML reaches rehype as raw text nodes in Astro's Markdown pipeline.
      if (node.type === 'raw' && node.value.includes('data-inline-svg')) {
        node.value = node.value.replace(tagPattern, inlineSvg);
      }
      node.children?.forEach(walk);
    })(tree);
  };
}
