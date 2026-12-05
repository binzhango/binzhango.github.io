import { SideNav, SideNavItem } from '@astryxdesign/core/SideNav';
import { Icon } from '@astryxdesign/core/Icon';
import { useHoverCard } from '@astryxdesign/core/HoverCard';

function PostLink({ href, title, label, chapter, current, published }) {
  const preview = useHoverCard({
    placement: 'end',
    alignment: 'start',
    delay: 450,
    hideDelay: 250,
    touchTrigger: 'none',
  });

  return (
    <>
      <SideNavItem
        ref={preview.ref}
        href={href}
        label={label ?? title}
        size="sm"
        isSelected={current}
        // The visible label may drop the series prefix; the name stays the full title.
        aria-label={title}
        data-chapter={chapter}
        aria-describedby={preview.describedBy}
      />
      {preview.renderHoverCard(
        <>
          <strong aria-hidden="true">{title}</strong>
          {published && <time dateTime={published.iso}>{published.label}</time>}
        </>,
        { className: 'sidebar-post-preview' },
      )}
    </>
  );
}

/** Group consecutive entries of one series so they can share a single label. */
function groupBySeries(entries) {
  const runs = [];
  for (const entry of entries) {
    const last = runs.at(-1);
    if (entry.seriesName && last?.seriesName === entry.seriesName) last.entries.push(entry);
    else runs.push({ seriesName: entry.seriesName, entries: [entry] });
  }
  return runs;
}

export default function PostSideNav({ groups }) {
  return (
    <SideNav id="blog-posts-nav" aria-label="Posts by year" className="post-side-nav">
      {groups.map(({ year, entries, open }) => (
        <details key={year} className="post-year" data-year={year} open={open}>
          <summary>
            <Icon icon="calendar" size="sm" color="inherit" />
            <span>{year}</span>
            <span className="post-year-count" aria-label={`${entries.length} posts`}>{entries.length}</span>
            <span className="post-year-chevron"><Icon icon="chevronRight" size="sm" color="inherit" /></span>
          </summary>
          <div className="post-year-entries">
            {groupBySeries(entries).map(run => run.seriesName ? (
              <div key={run.entries[0].href} className="post-series" role="group" aria-label={run.seriesName}>
                <p className="post-series-label" aria-hidden="true">{run.seriesName}</p>
                {run.entries.map(entry => <PostLink key={entry.href} {...entry} />)}
              </div>
            ) : run.entries.map(entry => <PostLink key={entry.href} {...entry} />))}
          </div>
        </details>
      ))}
    </SideNav>
  );
}
