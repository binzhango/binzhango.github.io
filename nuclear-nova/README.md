# Bin Zhang's blog

The source of https://binzhango.github.io: an Astro 7 static site with Markdown and MDX posts.

```bash
npm install
npm run dev                          # http://localhost:4321
npm run new:post -- --title "Title"  # scaffold a post
npm test && npx astro check          # unit tests and type check
npm run build                        # production build into dist/
```

Posts are in `src/content/docs/posts/<year>/`. The design tokens are in `src/styles/theme.css`.

`AGENTS.md` is the working guide for people and coding agents: commands, where things are, the
design system, how to write a post and how to verify a change.
