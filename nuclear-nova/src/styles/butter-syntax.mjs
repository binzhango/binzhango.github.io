import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

// Syntax colors come from the site theme, so code blocks and prose share one palette.
// Resolved from the project root: this module is also bundled into the prerender chunk,
// where a path relative to import.meta.url no longer points at src/styles.
const css = readFileSync(resolve(process.cwd(), 'src/styles/theme.css'), 'utf8');
const colors = new Map(
  Array.from(css.matchAll(/--(color-[\w-]+): light-dark\((#[\da-f]+), (#[\da-f]+)\);/gi),
    ([, name, light, dark]) => [name, [light, dark]])
);

const scopes = {
  keyword: ['keyword', 'storage', 'variable.language'],
  string: ['string', 'markup.inline.raw', 'punctuation.definition.string'],
  comment: ['comment', 'punctuation.definition.comment'],
  number: ['constant.numeric'],
  function: ['entity.name.function', 'support.function', 'meta.function-call.generic.python'],
  type: ['entity.name.type', 'entity.name.class', 'support.type', 'support.class'],
  variable: ['variable.parameter', 'variable.other.normal.shell'],
  operator: ['keyword.operator'],
  constant: ['constant.language', 'constant.character', 'variable.other.constant', 'constant.other.option'],
  tag: ['entity.name.tag'],
  attribute: ['entity.other.attribute-name'],
  property: ['variable.other.property', 'support.type.property-name', 'punctuation.support.type.property-name', 'meta.object-literal.key'],
  punctuation: ['punctuation'],
};

/** Build a Shiki theme for one mode from the site's syntax tokens. */
function theme(mode, index) {
  const color = (name) => {
    const value = colors.get(name)?.[index];
    if (!value) throw new Error(`Missing theme color token: ${name}`);
    return value;
  };
  const foreground = color('color-text-primary');
  const background = color('color-background-surface');
  return {
    name: `butter-${mode}`,
    type: mode,
    colors: { 'editor.foreground': foreground, 'editor.background': background },
    tokenColors: Object.entries(scopes).map(([role, scope]) => ({
      scope,
      settings: { foreground: color(`color-syntax-${role}`) },
    })),
  };
}

export const butterSyntax = { light: theme('light', 0), dark: theme('dark', 1) };
