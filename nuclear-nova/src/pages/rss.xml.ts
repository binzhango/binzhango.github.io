import type { APIRoute } from 'astro';
import { getAllPosts, getPostPath } from '../utils/post-utils';
import { getPostExcerpt } from '../utils/excerpt';

const escapeXml = (value: string) => value
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;').replace(/'/g, '&apos;');

/** RSS 2.0 feed of every dated post, newest first. */
export const GET: APIRoute = async ({ site }) => {
  const origin = site ?? new URL('https://binzhango.net');
  const posts = (await getAllPosts())
    .filter((post) => post.data.date)
    .sort((a, b) => b.data.date!.getTime() - a.data.date!.getTime());
  const items = posts.map((post) => {
    const url = new URL(getPostPath(post), origin).toString();
    const summary = post.data.excerpt ?? post.data.description ?? getPostExcerpt(post, 240) ?? '';
    return [
      '    <item>',
      `      <title>${escapeXml(post.data.title)}</title>`,
      `      <link>${url}</link>`,
      `      <guid isPermaLink="true">${url}</guid>`,
      `      <pubDate>${post.data.date!.toUTCString()}</pubDate>`,
      ...(post.data.categories ?? []).map((category) => `      <category>${escapeXml(category)}</category>`),
      `      <description>${escapeXml(summary)}</description>`,
      '    </item>',
    ].join('\n');
  });
  const feedUrl = new URL('/rss.xml', origin).toString();
  const body = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Bin Zhang's Blog</title>
    <link>${new URL('/', origin).toString()}</link>
    <description>Notes on AI systems, retrieval, and data engineering by Bin Zhang.</description>
    <language>en</language>
    <atom:link href="${feedUrl}" rel="self" type="application/rss+xml" />
${items.join('\n')}
  </channel>
</rss>
`;
  return new Response(body, { headers: { 'Content-Type': 'application/rss+xml; charset=utf-8' } });
};
