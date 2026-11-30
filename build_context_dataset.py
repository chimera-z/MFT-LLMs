"""Build a context-enriched version of the EACL 2021 misogyny dataset.

Each output row represents one labeled entry. In addition to the separate
`comment` and `parent_context` columns, `comment_history` contains the entire
available ancestor path in reading order. The target row retains its natural
role (post, first reply, second reply, etc.) and is explicitly marked:

    Thread post text: ...

    First reply: ...

    Second reply (text to classify): ...

If the target row is the original post, its entire history is simply:

    Thread post text (text to classify): ...

Only the replies on the target's *parent chain* are included, not unrelated
sibling replies in the same Reddit thread. Missing parents are marked rather
than invented. The official evaluation CSV is optional.

Example usage:
    python build_context_dataset_fixed.py \
        --main data/online-misoginy-eacl2021.csv \
        --eval data/eacl2021_comments_labels.csv \
        --out data/context_dataset.csv
"""

import argparse
import csv
from pathlib import Path

UNAVAILABLE = "[unavailable comment]"
EMPTY = "[empty]"


def load_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def dedupe(rows):
    """Keep the first occurrence of each entry_id."""
    seen, out = set(), []
    for row in rows:
        entry_id = row["entry_id"].strip()
        if entry_id not in seen:
            seen.add(entry_id)
            out.append(row)
    return out


def bare_id(reddit_id):
    """Remove the Reddit t1_ (comment) / t3_ (submission) prefix if present."""
    reddit_id = (reddit_id or "").strip()
    if reddit_id.startswith(("t1_", "t3_")):
        return reddit_id[3:]
    return reddit_id


def body_text(row):
    return (row["body"] or "").strip() or EMPTY


def is_post(row):
    return not (row["parent_id"] or "").strip()


def build_ancestor_chain(row, by_id):
    """Return ancestors in post-to-parent order, using None for missing rows.

    If the chain breaks on a missing parent, the submission can often still be
    recovered from link_id, but the intervening replies cannot be reconstructed.
    """
    chain = []
    current = row
    visited = {bare_id(row["entry_id"])}

    while (current["parent_id"] or "").strip():
        parent_id = bare_id(current["parent_id"])
        if parent_id in visited:
            break  # malformed cycle
        visited.add(parent_id)

        parent = by_id.get(parent_id)
        chain.append(parent)
        if parent is None:
            root_id = bare_id(row.get("link_id", ""))
            if root_id and root_id not in visited:
                root = by_id.get(root_id)
                if root is not None:
                    chain.append(root)
            break
        current = parent

    chain.reverse()
    return chain


def format_context(chain):
    """Retain the existing author-labeled ancestor-only column."""
    blocks = []
    for ancestor in chain:
        if ancestor is None:
            blocks.append(UNAVAILABLE)
        elif is_post(ancestor):
            blocks.append(f"Thread post: {body_text(ancestor)}")
        else:
            blocks.append(f"u/{ancestor['author']}: {body_text(ancestor)}")
    return "\n\n".join(blocks)


def ordinal(n):
    names = {1: "First", 2: "Second", 3: "Third", 4: "Fourth",
             5: "Fifth", 6: "Sixth", 7: "Seventh", 8: "Eighth",
             9: "Ninth", 10: "Tenth"}
    return names.get(n, f"Reply {n}")


def format_comment_history(chain, row):
    """Format the post-to-target path, marking the *current row* by its role.

    The post can itself be the target; a reply target is labeled by its
    position along the ancestor path. If part of that path is missing, avoid
    assigning a potentially incorrect reply number.
    """
    if is_post(row):
        return f"Thread post text [TEXT TO CLASSIFY]: {body_text(row)}"

    blocks = []
    complete = bool(chain) and chain[0] is not None and is_post(chain[0])
    replies = chain

    if complete:
        blocks.append(f"Thread post text: {body_text(chain[0])}")
        replies = chain[1:]
    else:
        blocks.append("Thread post text: [unavailable]")
        # A t3_ parent is the post itself, not an unknown earlier reply.
        if (row["parent_id"] or "").startswith("t3_") and len(chain) == 1:
            replies = []

    # Only label replies First/Second/... when the path is fully known.
    numbered = complete and all(ancestor is not None for ancestor in replies)
    for i, ancestor in enumerate(replies, start=1):
        if ancestor is None:
            blocks.append(f"Earlier reply (position unknown): {UNAVAILABLE}")
        else:
            label = f"{ordinal(i)} reply" if numbered and i <= 10 else (
                ordinal(i) if numbered else "Earlier reply (position unknown)"
            )
            blocks.append(f"{label}: {body_text(ancestor)}")

    target_label = (
        f"{ordinal(len(replies) + 1)} reply" if numbered and len(replies) < 10 else
        (f"Reply {len(replies) + 1}" if numbered else "Reply")
    )
    blocks.append(f"{target_label} [TEXT TO CLASSIFY]: {body_text(row)}")
    return "\n\n".join(blocks)


def main(main_csv, eval_csv, out_csv):
    rows = dedupe(load_rows(main_csv))
    by_id = {bare_id(row["entry_id"]): row for row in rows}

    eval_path = Path(eval_csv) if eval_csv else None
    eval_ids = None
    if eval_path is not None and eval_path.is_file():
        eval_ids = {bare_id(row["entry_id"]) for row in load_rows(eval_path)}
    else:
        print("Official eval CSV not found; in_eval_file will be blank.")

    print(f"Unique entries: {len(rows)}")
    output_rows = []
    for row in rows:
        chain = build_ancestor_chain(row, by_id)
        n_available = sum(ancestor is not None for ancestor in chain)
        post_body = body_text(chain[0]) if chain and chain[0] is not None and is_post(chain[0]) else ""
        label_text = (row["level_1"] or "").strip()

        output_rows.append({
            "entry_id": row["entry_id"],
            "subreddit": row["subreddit"],
            "split": row["split"],
            "label": 1 if label_text == "Misogynistic" else 0,
            "label_text": label_text,
            #"level_2": row["level_2"],
            #"level_3": row["level_3"],
            #"strength": row["strength"],
            #"comment": (row["body"] or "").strip(),
            "has_context": n_available > 0,
            "context_depth": len(chain),
            "n_context_available": n_available,
            #"post_body": post_body,
            #"parent_context": format_context(chain),
            "comment": format_comment_history(chain, row),
            "in_eval_file": (bare_id(row["entry_id"]) in eval_ids) if eval_ids is not None else "",
        })

    fields = [
        "entry_id", 
        "subreddit", 
        "split", 
        "label", 
        "label_text",
        #"level_2", 
        #"level_3", 
        #"strength", 
        #"comment", 
        "has_context",
        "context_depth", 
        "n_context_available", 
        #"post_body",
        #"parent_context", 
        "comment", 
        "in_eval_file"
        ]
    output_path = Path(out_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    n_mis = sum(row["label"] for row in output_rows)
    n_with_context = sum(row["has_context"] for row in output_rows)
    print(f"Wrote {len(output_rows)} rows -> {output_path}")
    print(f"Misogynistic: {n_mis}; non-misogynistic: {len(output_rows) - n_mis}")
    print(f"Rows with available context: {n_with_context}")
    print(f"Rows with missing ancestors: {sum(row['n_context_available'] < row['context_depth'] for row in output_rows)}")
    if eval_ids is not None:
        print(f"Rows in official eval file: {sum(row['in_eval_file'] for row in output_rows)}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", default="data/online-misoginy-eacl2021.csv",
                        help="Path to original labeled dataset")
    parser.add_argument("--eval", default="data/eacl2021_comments_labels.csv",
                        help="Optional official evaluation file")
    parser.add_argument("--out", default="data/context_dataset.csv",
                        help="Where to write the enriched CSV")
    args = parser.parse_args()
    raise SystemExit(main(args.main, args.eval, args.out))
