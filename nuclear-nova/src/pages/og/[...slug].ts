import { getCollection } from 'astro:content';
import { OGImageRoute } from 'astro-og-canvas';
import { slugifyId } from '../../utils/post-utils';

const entries = await getCollection('blog');
const sitePage = { data: { title: "Bin Zhang's Blog", description: 'Notes on AI systems, retrieval, and data engineering.' } };
// `site` is the preview image for the homepage and every listing page.
const pages: Record<string, { data: { title: string; excerpt?: string; description?: string } }> = {
    ...Object.fromEntries(entries.map(({ data, id }) => [slugifyId(id), { data }])),
    site: sitePage,
};
const localFonts = [
    './src/assets/fonts/inter-latin-400-normal.woff2',
    './src/assets/fonts/inter-latin-700-normal.woff2',
];

export const { getStaticPaths, GET } = await OGImageRoute({
    pages,
    getImageOptions: (_id, page: (typeof pages)[string]) => {
        return {
            title: page.data.title || "Bin Zhang's Blog",
            description: page.data.excerpt || page.data.description || '',
            // Matches the site: dark paper, one accent rule on the left edge.
            bgGradient: [[15, 16, 18], [27, 29, 32]],
            border: { color: [255, 122, 69], width: 14, side: 'inline-start' },
            padding: 96,
            font: {
                title: {
                    size: 68,
                    lineHeight: 1.15,
                    weight: 'Bold',
                    color: [237, 237, 238],
                },
                description: {
                    size: 32,
                    lineHeight: 1.45,
                    weight: 'Normal',
                    color: [154, 156, 161],
                },
            },
            fonts: localFonts,
            quality: 90,
        };
    },
});
