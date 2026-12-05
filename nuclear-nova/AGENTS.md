# Agent guide: Bin Zhang's blog

An Astro 7 static site, live at https://binzhango.github.io. All site code is in this folder
(`nuclear-nova/`); run every command from here. Read this file before you change anything.

## Ground rules

- **Look before you edit.** Open the rendered page before and after a visual change: desktop
  (about 1440 px) and mobile (about 390 px), light and dark. A passing build is not a visual check.
- **Change the system, not the instance.** Colours, fonts, radii and shadows are tokens in
  `src/styles/theme.css`. Use a token. Never hard-code a colour, font or radius in a component.
- **Work on a branch and stop there.** Commit locally. Do not push, open a pull request, merge or
  deploy unless Bin asks. `binzhango-server` is the production branch: a push to it deploys.
- **Keep the tests true.** The browser tests assert colours, fonts and layout. When you change the
  design on purpose, update the assertion in the same commit. Never delete one to get a green run.
- **Leave generated output alone:** `dist/`, `.astro/`, `public/card-studio/`, `node_modules/`.

## Commands

| Task | Command |
| --- | --- |
| Dev server | `npm run dev` (http://localhost:4321). If it reports a server already running, run `npx astro dev stop` first. |
| New post | `npm run new:post -- --title "Title"` (add `--mdx` for MDX) |
| Unit tests | `npm test` |
| Type check | `npx astro check` |
| Production build | `DEPLOY_TARGET=github-pages SITE_URL=https://binzhango.github.io npm run build` |
| Browser tests | Build, serve it with `python3 -m http.server 4323 --bind 127.0.0.1 --directory dist`, then `npx playwright test --config scripts/interview/playwright.config.ts` (about 3 minutes; add `blog-release` to run only the 15-second blog suite) |

CI (`../.github/workflows/nuclear-nova-ci.yml`) runs the unit tests, the type check and the build.
It does not run the browser tests: run them yourself after any layout or style change.

## Where things are

| What | Where |
| --- | --- |
| Posts | `src/content/docs/posts/<year>/<MM-DD-slug>.md` or `.mdx` |
| Frontmatter schema, allowed categories | `src/content.config.ts` |
| Reading collections (series and their order) | `src/utils/collections.ts` |
| Page shell: header, footer, social metadata | `src/layouts/BaseLayout.astro` |
| Pages | `src/pages/`: home `index.astro`, article `posts/[...slug].astro`, `archive/`, `collections/`; the blog list is `src/components/BlogIndex.astro` |
| Design tokens | `src/styles/theme.css`; short aliases in `src/styles/butter.css` |
| Base type and shared utilities | `src/styles/global.css` |
| Article prose, code, tables, callouts | `src/styles/article.css`, `src/styles/article-butter.css` |
| Styles for one article or series | `rag-series.css`, `jev-article.css`, `memory-decisions-article.css`, `interview.css` in `src/styles/` |
| Markdown pipeline | `astro.config.mjs`, `src/plugins/` |
| Diagrams | Inline SVG and exports in `public/diagrams/<series>/`; styles in `src/styles/diagram.css`; Archify and draw.io sources in `tools/` |
| Browser tests | `tests/browser/*.e2e.ts` |

## Design system

The look is an engineer's notebook: warm off-white paper, near-black ink, one orange accent,
hairlines instead of cards, and mono labels for metadata. Keep it quiet; the text is the content.

- **Colour.** Use the aliases `--canvas`, `--surface`, `--surface-muted`, `--ink`, `--body-text`,
  `--muted`, `--line`, `--accent` (accent text) and `--accent-fill` (accent rules and marks).
  There is one accent. Use it for link underlines, the current item and small markers, never for
  large fills, headings or body text.
- **Data hues.** `--blue`, `--teal`, `--violet`, `--amber` and `--rose` are for syntax
  highlighting, callout kinds and diagrams only. Topics and categories have no colour of their own.
  Bold text is ink at weight 600, never coloured.
- **Type.** Geist for text; Geist Mono for code and for all metadata (dates, counts, labels, tags).
  Both are self-hosted variable fonts in `src/assets/fonts/`. Do not add a font. Headings are
  weight 600 with negative letter-spacing.
- **Labels.** Metadata is small, mono and uppercase: use `.eyebrow`. Categories use
  `CategoryBadge` (`.taxonomy-label`) and tags use `TagBadge` (`.taxonomy-tag`). No pills and no
  coloured badges.
- **Shape and depth.** Radii come from `--radius-inner` (4 px), `--radius-element` (6 px) and
  `--radius-container` (10 px). Separate things with a 1 px `--line` border. Shadows
  (`--shadow-low`, `-med`, `-high`) are for floating layers and hover only. No gradients, glows,
  decorative icons or emoji.
- **Buttons and links.** `.btn.btn--primary` (ink fill) and `.btn.btn--ghost` in `global.css`;
  `.text-link` for "more" links. Arrows are `→`, not `↗`.
- **Layout.** The page shell is `.site-shell` (76 rem). On an article, running text stays within
  `--prose-width` (37 rem) while code, tables and figures use the `--reading-width` column
  (50 rem); the outline sits in the right margin and there is no posts sidebar. Lists are rows of
  date, title, topic.
- **Blog and Archive are different pages.** Blog (`/posts/`) is paginated with excerpts. Archive
  (`/archive/`) is one line per post, grouped by year. Do not make them alike again.
- **Motion.** Colour and border transitions of 120 to 200 ms and a small slide on arrows. Honour
  `prefers-reduced-motion`. No entrance animations on text.
- **Themes.** Every colour must work in light and dark, so define it with a token or
  `light-dark()`. The site follows the visitor's system theme by default.
- **Astryx components** (`@astryxdesign/core`) run under `data-astryx-theme="butter"`, but the
  Butter palette is replaced by `theme.css`. Butter hard-codes blue on a few variants, so check the
  rendered colour whenever you use an Astryx component for the first time.

## Writing posts

```yaml
---
title: "Choosing a model API"
date: 2026-11-17
author: BZ
description: "One or two sentences. Shown under the title, in link previews and in the RSS feed."
categories:
  - AI ENGINEERING        # exactly one of the seven in src/content.config.ts
tags:
  - llm                   # lowercase, hyphenated
---
```

- `pin: true` puts a post first on the home page and the Blog list.
- A title of the form `RAG Engineering 07: Query Planning` is split into a series label and a
  title in lists and the sidebar (`getDisplayTitle` in `src/utils/presentation.ts`). To add a post
  to a collection, list its id in `src/utils/collections.ts`.
- Callouts: `:::note[Optional title]`, `:::tip`, `:::caution`, `:::danger`, closed with `:::`.
- Code: fenced blocks with a language; add `title="file.py"` for a file name. `// [!code ++]`,
  `// [!code --]` and `// [!code highlight]` mark lines.
- Tables: write a plain Markdown table. The build wraps it in a scrollable region; do not add a
  wrapper yourself. The RAG series has its own table variants in `rag-series.css`; do not add more.
- Math uses `$…$` and `$$…$$`. Mermaid fences are rendered to SVG at build time.
- Images go in `public/assets/images/<year>/`. For diagrams, see Diagrams below.
- For editorial style (paragraphs, emphasis, takeaways, diagrams), follow the skill at
  `../.codex/skills/blog-style-formatting/SKILL.md`. Where its general suggestions on accent
  colours or table variants differ from this guide, this guide wins.

## Diagrams

A diagram in an article is read at the column's width: 800 px on desktop, about 350 px on a phone.
Draw it for that size.

- **Inline figures are SVG files** in `public/diagrams/<series>/`, placed with
  `<img data-inline-svg src="/diagrams/…svg" alt="…">` inside `<figure class="diagram">`. The build
  inlines them (`src/plugins/rehype-inline-svg.mjs`), so they use the site's fonts and theme: one
  file serves light and dark. `rag-evidence-path.svg` in RAG 01 is the reference; copy its markup.
- **Use the `dg-` classes** from `src/styles/diagram.css` (`dg-node`, `dg-node--key`, `dg-title`,
  `dg-sub`, `dg-edge`, `dg-edge--policy`, `dg-label`, `dg-track`). No colours, fonts or `<style>`
  inside the file. Give each file its own marker id.
- **Size.** Use a viewBox about 840 wide, so one unit is close to one pixel: titles 13, sub-labels
  11, edge labels 10.5. Nothing may render below 9.5 px or scroll sideways. Add a stacked
  `*.narrow.svg` (viewBox about 350 wide) for phones, with the same nodes and labels.
- **Restraint.** Nodes are plain boxes; the accent (`dg-node--key`) marks the one element the figure
  is about; dashed edges mean a check or policy, solid edges mean data. Keep node text to a title
  and two short lines, and edge labels to one or two words. Pack the drawing: no empty lanes.
- **Archify is for the linked interactive page, not the inline figure.** Its canvas is 1,080 units
  wide with 7 to 10 unit text, which is unreadable in the column. Link to its HTML under the figure.
- **draw.io exports are loaded as images**, so they cannot use the site font or theme and need a
  light and a dark copy. The existing ones still use the old palette; prefer an inline SVG for new
  figures.
- **After editing an inlined SVG, re-save the post that uses it** (or run `npx astro dev --force`,
  or `npx astro build --force`): the content cache tracks the post, not the SVG.

## Before you say it is done

1. `npm test`, `npx astro check` and the production build pass.
2. For a visual change, the browser tests pass and you looked at the page at both widths in both
   themes, with no horizontal page scroll.
3. Report what you verified and what you did not.

## History, not instructions

`docs/astryx-butter-migration-plan.md`, `docs/cohesive-redesign-validation.md` and `tasks.md`
describe earlier designs (the yellow "Butter" theme and the Starlight migration). Do not follow
their colours, fonts or layout.
