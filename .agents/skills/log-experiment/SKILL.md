---
name: log-experiment
description: Register a proposed or completed investigation in the jepacollapse experiment index, assigning the next E-number and applying its MDX template. Use for tracking experiments or recording screens.
---

# Log experiment

Work from the jepacollapse root. Read `index/AGENTS.md`, `index/template/template.mdx`
and the relevant README sections. The live index defines IDs and relation types.

1. Check existing records for the same investigation, including run or array IDs.
   If it is already tracked, update that entry when requested. Otherwise take the
   next numeric ID per the index, reserve its directory with `mkdir` and copy
   the template to the matching MDX filename. Treat a directory collision as
   an allocation conflict. Recheck the index before retrying.
2. Fill in the frontmatter and sections directly. Replace the template's
   example links and seeds. Keep the `relations` key and discard the example
   entries. For a proposal, use `proposed` and `pending`, and keep planned
   measurements separate from observed results. For a retrospective, identify
   reconstructed hypotheses and distinguish the training revision from the
   commit that recorded results.
3. Keep evidence alongside the record. For a completed screen, select just its
   attempts from the source TSV, preserving the header, original run IDs and
   precision. Check the configuration and seed coverage before summarizing.
   A tracking request alone does not launch jobs or publish results.
4. After drafting the records, complete the YAML frontmatter `relations` list
   for each experiment. Compare its motivation, design and findings with
   relevant index entries, including others added in the same batch. For each
   connection, follow `index/template/template.mdx` and provide all three fields.
   - `type` uses the vocabulary in `index/AGENTS.md`, from the perspective of
     the current experiment. A planned repeat can use `replicates`. Reserve
     `supports` and `contradicts` for observed results.
   - `experiment` names the other experiment's existing ID.
   - `reason` briefly explains the specific finding, question or design choice
     that connects the two experiments.

   Preserve valid relations when updating a record. Use `relations: []` only
   when no relationship applies. Keep the Related Experiments section
   consistent with the frontmatter.
5. Reopen each saved record. Verify the folder, MDX filename, frontmatter ID
   and title agree. Check that `relations` is present, each entry has all three
   fields and each target resolves to a different record with a matching ID.
   Remove duplicate relations. Resolve local links and reconcile reported
   metrics with the saved evidence. Return the record path and the next
   available ID.
