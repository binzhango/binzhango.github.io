import { test, expect } from '@playwright/test';

const pages = [
  '/posts/2026/03-07-prompt-in-llm/',
  '/posts/2026/08-27-rag-engineering-01-inspectable-rag-baseline/',
  '/posts/2026/09-23-rag-engineering-10-security-governance/',
  '/posts/2025/09-29-langchain/',
  '/collections/rag-engineering/',
  '/posts/2026/12-10-cloud-gpu-training-lor-modal/',
  '/posts/2026/12-12-harnesstax-codex-session/',
];

for (const width of [375, 1440]) for (const theme of ['light', 'dark']) {
  test(`blog release at ${width}px in ${theme}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    for (const [index, path] of pages.entries()) {
      await page.goto(path);
      await page.evaluate(value => { window.theme?.setTheme(value as 'light' | 'dark'); }, theme);
      await expect(page.locator('main').first()).toBeVisible();
      const widthCheck = await page.evaluate(() => ({ viewport: innerWidth, page: document.documentElement.scrollWidth }));
      expect(widthCheck.page <= widthCheck.viewport, path).toBe(true);
      if (index < 3) await expect(page.locator('article.post')).toBeVisible();
      if (path.endsWith('/12-12-harnesstax-codex-session/')) {
        const regions = page.locator('.post-content .table-scroll');
        await expect(regions.first()).toBeVisible();
        const overflow = await regions.evaluateAll(tables =>
          tables.filter(table => table.scrollWidth > table.clientWidth + 1).map(table => table.getAttribute('aria-label'))
        );
        expect(overflow, 'All session metrics should fit without horizontal scrolling').toEqual([]);
      }
    }
  });
}

test('inference walkthrough anchors and PDF reader are usable', async ({ page }) => {
  await page.goto('/posts/2026/03-07-prompt-in-llm/');
  const links = page.locator('.reading-map a');
  await expect(links).toHaveCount(7);
  for (const link of await links.all()) {
    const hash = await link.getAttribute('href');
    expect(await page.locator(hash!).count()).toBe(1);
  }
  await page.locator('.pdf-disclosure summary').click();
  const frame = page.frameLocator('.pdf-embed iframe');
  await expect(frame.locator('#viewerContainer')).toBeVisible();
  await expect(frame.locator('#status')).toBeHidden({ timeout: 20_000 });
});

test('article contents group deep headings and navigate with the keyboard', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/posts/2020/batch-normalization/');
  const outline = page.getByRole('navigation', { name: 'On this page' });
  const branch = outline.getByRole('treeitem', { name: 'Independent and identically distributed (IID)', exact: true });
  const leaf = outline.getByRole('treeitem', { name: 'Whitening', exact: true });
  await expect(branch).toHaveAttribute('aria-level', '2');
  await expect(leaf).toHaveAttribute('aria-level', '3');
  await expect(branch.getByRole('treeitem', { name: 'Whitening' })).toBeVisible();
  await branch.press('ArrowLeft');
  await expect(branch).toHaveAttribute('aria-expanded', 'false');
  await expect(leaf).toBeHidden();
  await branch.press('ArrowRight');
  await leaf.press('Enter');
  await expect(page).toHaveURL(/#whitening$/);
  await expect(leaf.getByRole('link')).toHaveAttribute('aria-current', 'location');

  await page.setViewportSize({ width: 390, height: 900 });
  const disclosure = page.locator('.post-mobile-contents details');
  await disclosure.locator('summary').click();
  await expect(disclosure.getByRole('treeitem', { name: 'Whitening', exact: true })).toBeVisible();
});

// Articles use a reading layout without the posts sidebar; the listing pages keep it.
test('article pages keep the reading column free of the posts sidebar', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/posts/2026/03-07-prompt-in-llm/');
  await expect(page.locator('article.post')).toBeVisible();
  await expect(page.locator('.blog-primary')).toHaveCount(0);
  await expect(page.getByRole('navigation', { name: 'On this page' })).toBeVisible();
  const prose = page.locator('.post-content > p').first();
  const { width } = (await prose.boundingBox())!;
  const fontSize = await prose.evaluate((node) => parseFloat(getComputedStyle(node).fontSize));
  // Running text stays near a 70-80 character measure.
  expect(width / fontSize).toBeLessThanOrEqual(42);
});

test('left sidebar collapses and navigates posts by year', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/posts/');
  const sidebar = page.locator('.blog-primary');
  const collapse = sidebar.getByRole('button', { name: 'Collapse posts sidebar' });
  const expand = sidebar.getByRole('button', { name: 'Expand posts sidebar' });
  const nav = sidebar.getByRole('navigation', { name: 'Posts by year' });
  const main = page.locator('.blog-main');
  await expect(nav).toBeVisible();
  const expanded = (await sidebar.boundingBox())!;
  const mainStart = (await main.boundingBox())!.x;
  expect(expanded.x).toBeLessThan(mainStart);

  await expect(collapse).toHaveAttribute('aria-expanded', 'true');
  await collapse.press('Enter');
  await expect(expand).toBeFocused();
  await expect(expand).toHaveAttribute('aria-expanded', 'false');
  await expect(expand).toHaveText('Posts');
  await expect(nav).toBeHidden();
  await expect.poll(async () => {
    const { width, height } = (await sidebar.boundingBox())!;
    return [width, height];
  }).toEqual([84, 40]);
  const collapsed = (await sidebar.boundingBox())!;
  expect(collapsed.x).toBe(expanded.x);
  expect((await main.boundingBox())!.x).toBeLessThan(mainStart);
  await page.reload();
  await expect(nav).toBeHidden();
  await expand.press('Enter');
  await expect(collapse).toBeFocused();
  const older = nav.locator('.post-year').filter({ has: page.getByText('2025', { exact: true }) });
  await expect(older).not.toHaveAttribute('open', '');
  await older.locator('summary').press('Enter');
  const search = sidebar.getByRole('searchbox', { name: 'Find a post' });
  await search.fill('2024 autogen');
  await expect(nav.getByRole('link', { name: 'AutoGen HttpClient' })).toBeVisible();
  await expect(older).toBeHidden();
  await search.fill('no-such-post-42');
  await expect(sidebar.locator('.blog-posts-search').getByRole('status')).toHaveText('No matching posts.');
  await search.clear();
  await expect(older).toHaveAttribute('open', '');

  await page.setViewportSize({ width: 390, height: 900 });
  await expect(nav).toBeHidden();
  await expect(collapse).toBeHidden();
  await sidebar.locator('.blog-posts > summary').press('Enter');
  await expect(nav).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await older.locator('a[href="/posts/2025/09-29-langchain/"]').click();
  await expect(page).toHaveURL(/\/posts\/2025\/09-29-langchain\/$/);
});

test('sidebar post previews reveal truncated titles on hover and keyboard focus', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/posts/');
  const nav = page.getByRole('navigation', { name: 'Posts by year' });
  const link = nav.locator('a[href="/posts/2026/03-07-prompt-in-llm/"]');
  const title = (await link.textContent())!.trim();
  const card = page.locator('.sidebar-post-preview');
  const hydratedSidebar = page.locator('astro-island:not([ssr]):has(#blog-posts-nav)');

  await expect(hydratedSidebar).toHaveCount(1);
  // Titles wrap instead of being cut on one line; nothing in the open year is clipped.
  const clipped = await nav.locator('.post-year[open] a > span').evaluateAll(
    spans => spans.filter(span => span.scrollHeight > span.clientHeight + 1 || span.scrollWidth > span.clientWidth + 1).length);
  expect(clipped).toBe(0);
  await expect(link).toHaveAccessibleName(title);
  // Series posts show a chapter number and a shared label; the name keeps the full title.
  const chapter = nav.locator('a[href="/posts/2026/09-23-rag-engineering-10-security-governance/"]');
  await expect(chapter).toHaveText('Secure and Operate a RAG System');
  await expect(chapter).toHaveAttribute('data-chapter', '10');
  await expect(chapter).toHaveAccessibleName('RAG Engineering 10: Secure and Operate a RAG System');
  await expect(nav.locator('.post-series-label').first()).toHaveText('RAG Engineering');
  await link.hover();
  await expect(card.locator('strong')).toHaveText(title);
  await expect(card.locator('time')).toHaveAttribute('datetime', '2026-03-07');
  await card.hover();
  await expect(card).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(card).toBeHidden();

  await page.mouse.move(0, 0);
  await page.reload();
  await expect(hydratedSidebar).toHaveCount(1);
  const search = page.getByRole('searchbox', { name: 'Find a post' });
  await search.fill('rag engineering 10');
  await expect(chapter).toBeVisible();
  await expect(nav.locator('a:visible')).toHaveCount(1);
  await search.fill('From Prompt to Response');
  await expect(nav.locator('.post-series')).toBeHidden();
  await search.press('Tab');
  await page.keyboard.press('Tab');
  await expect(link).toBeFocused();
  await expect(card).toBeVisible();
});

test('code tokens have distinct syntax colors in both themes', async ({ page }) => {
  await page.goto('/posts/2026/08-27-rag-engineering-01-inspectable-rag-baseline/');
  const json = page.locator('pre[data-language="json"]').first();
  const key = json.locator('code span[style*="--shiki-light:"]').filter({ hasText: /chunk_id/ }).first();
  const value = json.locator('code span[style*="--shiki-light:"]').filter({ hasText: /support-v2:p1:0/ }).first();
  const python = page.locator('pre[data-language="python"]').first();
  const keyword = python.locator('code span[style*="--shiki-light:"]').filter({ hasText: /^assert$/ }).first();

  await expect(key).toHaveCSS('color', 'rgb(15, 106, 143)');
  await expect(value).toHaveCSS('color', 'rgb(26, 122, 74)');
  await expect(keyword).toHaveCSS('color', 'rgb(180, 56, 11)');
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(key).toHaveCSS('color', 'rgb(108, 199, 230)');
  await expect(value).toHaveCSS('color', 'rgb(127, 214, 164)');
  await expect(keyword).toHaveCSS('color', 'rgb(255, 139, 94)');
});

test('inline code is a neutral chip in both themes', async ({ page }) => {
  await page.goto('/posts/2024/how-to-execute-python-module/');
  const inlineCode = page.locator('.post-content p > code').filter({ hasText: /^runpy$/ });
  await expect(inlineCode).toHaveCSS('color', 'rgb(23, 24, 26)');
  await expect(inlineCode).toHaveCSS('box-shadow', /inset/);
  await expect(inlineCode).toHaveCSS('font-family', /^"Geist Mono"/);
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(inlineCode).toHaveCSS('color', 'rgb(237, 237, 238)');
  await expect(inlineCode).toHaveCSS('box-shadow', /inset/);
});

test('paragraph emphasis stays in ink; only caution takes a hue', async ({ page }) => {
  await page.goto('/posts/2026/09-14-rag-engineering-07-query-planning-safe-structured-retrieval/');
  const prose = page.locator('.post-content');
  const defaultBold = prose.locator('p strong').filter({ hasText: /^illustrative plan$/ });
  const process = prose.locator('p strong').filter({ hasText: /^illustrative intermediate representation$/ });
  const caution = prose.locator('p strong').filter({ hasText: /^SQL example$/ });
  await process.evaluate((term) => term.setAttribute('data-emphasis', 'process'));
  await caution.evaluate((term) => term.setAttribute('data-emphasis', 'caution'));

  await expect(defaultBold).toHaveCSS('color', 'rgb(23, 24, 26)');
  await expect(defaultBold).toHaveCSS('font-weight', '600');
  await expect(process).toHaveCSS('color', 'rgb(23, 24, 26)');
  await expect(caution).toHaveCSS('color', 'rgb(154, 87, 0)');
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(defaultBold).toHaveCSS('color', 'rgb(237, 237, 238)');
  await expect(process).toHaveCSS('color', 'rgb(237, 237, 238)');
  await expect(caution).toHaveCSS('color', 'rgb(242, 184, 102)');
});

test('site theme follows the homepage toggle and persists across navigation', async ({ page }) => {
  await page.goto('/');
  const primary = page.getByRole('link', { name: 'Browse articles' });
  const secondary = page.getByRole('link', { name: 'Reading collections' });
  const title = page.getByRole('heading', { level: 1 });
  await expect(page.locator('body')).toHaveCSS('background-color', 'rgb(251, 250, 248)');
  await expect(title).toHaveCSS('color', 'rgb(23, 24, 26)');
  await expect(title).toHaveCSS('font-family', /^Geist,/);
  await expect.poll(() => page.evaluate(() => [...document.fonts].some(font => font.family === 'Geist' && font.status === 'loaded'))).toBe(true);
  await expect(primary).toHaveCSS('background-color', 'rgb(23, 24, 26)');
  await expect(primary).toHaveCSS('color', 'rgb(251, 250, 248)');
  await expect(primary).toHaveCSS('border-radius', '6px');
  await expect(primary).toHaveCSS('height', '44px');
  await expect(secondary).toHaveCSS('border-top-color', 'rgb(207, 204, 197)');
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(page.locator('body')).toHaveCSS('background-color', 'rgb(15, 16, 18)');
  await expect(title).toHaveCSS('color', 'rgb(237, 237, 238)');
  await expect(primary).toHaveCSS('background-color', 'rgb(237, 237, 238)');
  await expect(primary).toHaveCSS('color', 'rgb(15, 16, 18)');
  await expect(secondary).toHaveCSS('border-top-color', 'rgb(61, 64, 71)');
  await primary.click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});

test('every page ships social metadata, a feed link, and a designed 404', async ({ page, request }) => {
  await page.goto('/posts/2026/11-17-understanding-model-apis/');
  await expect(page.locator('meta[property="og:type"]')).toHaveAttribute('content', 'article');
  await expect(page.locator('meta[property="og:image"]')).toHaveAttribute('content', /\/og\/2026\/11-17-understanding-model-apis\.png$/);
  await expect(page.locator('meta[name="twitter:card"]')).toHaveAttribute('content', 'summary_large_image');
  await expect(page.locator('link[rel="alternate"][type="application/rss+xml"]')).toHaveAttribute('href', '/rss.xml');
  const feed = await request.get('/rss.xml');
  expect(feed.ok()).toBe(true);
  expect(await feed.text()).toContain('<title>Choosing a model API</title>');
  await page.goto('/404.html');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('not in the index');
  await expect(page.getByRole('link', { name: 'Browse articles' })).toBeVisible();
});

test('representative blog figures load and stay readable', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 900 });
  await page.goto('/posts/2026/08-30-rag-engineering-02-chunking-is-a-retrieval-decision/');
  const diagram = page.locator('.rag-diagram').first();
  await diagram.scrollIntoViewIfNeeded();
  await expect(diagram.locator('.rag-figure-light')).toHaveJSProperty('complete', true);
  expect(await diagram.locator('.rag-figure-light').evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);
  await page.goto('/posts/2026/08-27-rag-engineering-01-inspectable-rag-baseline/');
  await expect(page.locator('.rag-table').first()).toBeVisible();
  await page.goto('/posts/2026/03-07-prompt-in-llm/');
  await expect(page.locator('.reading-map')).toBeVisible();
});

test('inline SVG diagrams fit the column, use the site font and theme, and swap layout on phones', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/posts/2026/08-27-rag-engineering-01-inspectable-rag-baseline/');
  const figure = page.locator('figure.diagram').first();
  const wide = figure.locator('svg.diagram__wide');
  const narrow = figure.locator('svg.diagram__narrow');
  await expect(wide).toBeVisible();
  await expect(narrow).toBeHidden();
  await expect(wide).toHaveAttribute('role', 'img');
  await expect(wide).toHaveAccessibleName(/^Two tracks meet at the search index/);
  // No sideways scrolling: the drawing is exactly as wide as its frame.
  const fit = await figure.evaluate((element) => {
    const svg = element.querySelector('svg.diagram__wide')!;
    const body = element.querySelector('.diagram__body')!;
    return { svg: svg.getBoundingClientRect().width, body: body.clientWidth, scrolls: body.scrollWidth > body.clientWidth };
  });
  expect(fit.scrolls).toBe(false);
  expect(Math.abs(fit.svg - fit.body)).toBeLessThan(1);
  // Text is real text in the site font, never smaller than 9.5px on screen, and stays inside its box.
  const text = await wide.evaluate((svg: SVGSVGElement) => {
    const scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
    const sizes = Array.from(svg.querySelectorAll('text'), (node) => parseFloat(getComputedStyle(node).fontSize) * scale);
    const overflowing = Array.from(svg.querySelectorAll('g')).flatMap((group) => {
      const rect = group.querySelector<SVGRectElement>('rect.dg-node');
      if (!rect || rect.width.baseVal.value < 40) return [];
      const box = rect.getBBox();
      return Array.from(group.querySelectorAll('text')).filter((node) => {
        const bounds = node.getBBox();
        return bounds.x + bounds.width > box.x + box.width - 4;
      }).map((node) => node.textContent);
    });
    return { smallest: Math.min(...sizes), overflowing, font: getComputedStyle(svg.querySelector('.dg-title')!).fontFamily };
  });
  expect(text.smallest).toBeGreaterThanOrEqual(9.5);
  expect(text.overflowing).toEqual([]);
  expect(text.font).toMatch(/^Geist,/);
  const key = wide.locator('.dg-node--key');
  await expect(key).toHaveCount(2);
  await expect(key.first()).toHaveCSS('stroke', 'rgb(208, 68, 10)');
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(key.first()).toHaveCSS('stroke', 'rgb(255, 122, 69)');
  await expect(wide.locator('.dg-title').first()).toHaveCSS('fill', 'rgb(237, 237, 238)');

  await page.setViewportSize({ width: 390, height: 900 });
  await expect(narrow).toBeVisible();
  await expect(wide).toBeHidden();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('article lightbox opens by keyboard and returns focus', async ({ page }) => {
  await page.goto('/posts/2025/07-16-fastmcp-mcp-server/');
  const image = page.locator('.article-image-link:visible').first();
  await image.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(image).toBeFocused();
});

test('previous and next cards mirror each other with arrows on the outer edges', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/posts/2026/11-05-hindsight-jev-memory-informed-decisions/');
  const prev = page.locator('.post-nav__link--prev');
  const next = page.locator('.post-nav__link--next');
  const box = async (locator: ReturnType<typeof page.locator>) => (await locator.boundingBox())!;
  expect((await box(prev.locator('.post-nav__icon'))).x).toBeLessThan((await box(prev.locator('.post-nav__title'))).x);
  expect((await box(next.locator('.post-nav__icon'))).x).toBeGreaterThan((await box(next.locator('.post-nav__title'))).x);
  await expect(next).toHaveCSS('text-align', 'right');
  await expect(prev).toHaveAccessibleName(/^Previous/);
  await expect(next).toHaveAccessibleName(/^Next/);
});

test('the bottom pager is centred under the list and stays on one row', async ({ page }) => {
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/posts/page/3/');
    const pager = page.getByRole('navigation', { name: 'Blog pagination (bottom)' });
    const list = (await page.locator('.blog-main .post-list').boundingBox())!;
    const buttons = await pager.locator('.astryx-button').evaluateAll(
      nodes => nodes.map(node => { const { left, right, top } = node.getBoundingClientRect(); return { left, right, top }; }));
    const centre = (buttons[0].left + buttons.at(-1)!.right) / 2;
    expect(Math.abs(centre - (list.x + list.width / 2))).toBeLessThan(2);
    expect(new Set(buttons.map(button => Math.round(button.top))).size).toBe(1);
  }
  const current = page.getByRole('navigation', { name: 'Blog pagination (bottom)' }).locator('[aria-current="page"]');
  await expect(current).toHaveText('3');
  await expect(current).toHaveCSS('background-color', 'rgb(23, 24, 26)');
});

test('the archive is a compact index, distinct from the paginated blog listing', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/archive/');
  const rows = page.locator('.archive-row');
  // Every post on one page, one line each: no excerpts and no posts sidebar.
  expect(await rows.count()).toBeGreaterThan(60);
  await expect(page.locator('.blog-primary')).toHaveCount(0);
  await expect(page.locator('.archive-row p')).toHaveCount(0);
  const first = (await rows.first().boundingBox())!;
  expect(first.height).toBeLessThan(60);
  // Newest first across the entire archive, with no pinned post on top.
  const dates = await rows.locator('time').evaluateAll(nodes => nodes.map(node => node.getAttribute('datetime')!));
  expect(dates).toHaveLength(await rows.count());
  expect(dates).toEqual([...dates].sort().reverse());
  await expect(page.locator('.archive-row__title[href="/posts/2026/12-10-cloud-gpu-training-lor-modal/"]'))
    .toHaveAccessibleName('Cloud GPU training with Lor and Modal');
  await expect(page.locator('.archive-row__title[href="/posts/2026/11-17-understanding-model-apis/"]'))
    .toHaveAccessibleName('Choosing a model API');
  // Series posts keep their full title as the accessible name.
  await expect(page.locator('.archive-row__title[href="/posts/2026/09-23-rag-engineering-10-security-governance/"]'))
    .toHaveAccessibleName('RAG Engineering 10: Secure and Operate a RAG System');

  await page.locator('.archive-years a[href="#y2024"]').click();
  await expect(page).toHaveURL(/#y2024$/);
  await expect(page.locator('#y2024 .archive-year__label')).toBeInViewport();
  await page.locator('#y2024 h2 a').click();
  await expect(page).toHaveURL(/\/archive\/2024\/$/);
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('2024');
  await expect(page.locator('.archive-years a[aria-current="page"]')).toContainText('2024');
  await expect(page.locator('.archive-row')).toHaveCount(10);
  await page.locator('.archive-tags summary').click();
  await expect(page.locator('.archive-tags__links a').first()).toBeVisible();

  await page.setViewportSize({ width: 375, height: 900 });
  await page.goto('/archive/');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('RAG article navigation follows the ten-part series', async ({ page }) => {
  await page.goto('/posts/2026/08-27-rag-engineering-01-inspectable-rag-baseline/');
  await expect(page.locator('.post-nav__link--next')).toHaveAttribute('href', '/posts/2026/08-30-rag-engineering-02-chunking-is-a-retrieval-decision/');
  await page.goto('/posts/2026/09-23-rag-engineering-10-security-governance/');
  await expect(page.locator('.post-nav__link').first()).toHaveAttribute('href', '/posts/2026/09-20-rag-engineering-09-rag-evaluation-regression-gates/');
});
