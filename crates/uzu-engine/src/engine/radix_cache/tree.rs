//! Content-hashed compressed radix prefix tree for hybrid Attention + DeltaNet/ShortConv caching.
//!
//! Edges store variable-length token slices (`Vec<u64>`) indexed by an `xxhash`-based
//! child lookup table with exact `&[u64]` slice matching, eliminating hash-collision
//! ambiguity. For non-invertible recurrent/DeltaNet state, [`UnifiedRadixCache::match_prefix`]
//! walks upward from the deepest **fully matched** node to find the nearest ancestor
//! carrying a live [`CheckpointId`], ensuring replay always starts from a valid past state.

use std::collections::HashMap;

/// Default logical KV cache block granularity in tokens.
pub const DEFAULT_RADIX_BLOCK_TOKENS: usize = 16;

/// Opaque identifier for a DeltaNet/ShortConv state checkpoint attached to a radix node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CheckpointId(pub u64);

/// Opaque handle identifying a node inside [`UnifiedRadixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RadixNodeId(pub usize);

/// Semantic role of a checkpoint anchor attached to a radix prefix node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckpointAnchorKind {
    /// Initial system/prompt prefix anchor (`C0`). Never evicted from the radix tree or Tier 1 GPU pool.
    PinnedAnchorC0,
    /// Periodic checkpoint placed at regular intervals (e.g. every 8K–16K tokens).
    PeriodicBoundary,
    /// Junction created when a token sequence diverges or retries from a shared prefix.
    BranchJunction,
    /// Active generation frontier checkpoint.
    Frontier,
}

/// Result of matching or inserting a token sequence in [`UnifiedRadixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixMatch {
    /// Total number of leading tokens matched in the radix tree (may end mid-edge).
    pub matched_tokens: usize,
    /// Deepest fully matched node (`node.prefix_len <= matched_tokens`).
    pub matched_node: RadixNodeId,
    /// Nearest ancestor (or `matched_node` itself) with a live [`CheckpointId`].
    pub nearest_checkpoint_id: Option<CheckpointId>,
    /// Token prefix length at which `nearest_checkpoint_id` was captured (`0` if `None`).
    pub checkpoint_token_len: usize,
    /// Token index at which DeltaNet/ShortConv replay must begin (`== checkpoint_token_len`).
    pub replay_tokens_start: usize,
}

/// Summary statistics for [`UnifiedRadixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RadixCacheStats {
    pub total_nodes: usize,
    pub leaf_nodes: usize,
    pub pinned_nodes: usize,
    pub checkpointed_nodes: usize,
    pub total_cached_tokens: usize,
    pub total_kv_page_refs: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
}

/// A single node in the compressed radix tree.
#[derive(Debug, Clone)]
pub struct RadixNode {
    pub id: RadixNodeId,
    pub parent: Option<RadixNodeId>,
    /// Edge token slice from `parent` to this node (empty for root).
    pub tokens: Vec<u64>,
    /// Cumulative token count from root to the end of this node's edge.
    pub prefix_len: u32,
    /// Content hash over the full prefix from root through this node's edge.
    pub content_hash: u64,
    /// Optional checkpoint anchor classification.
    pub anchor: Option<CheckpointAnchorKind>,
    /// Optional DeltaNet/ShortConv state snapshot attached at `prefix_len`.
    pub checkpoint_id: Option<CheckpointId>,
    /// Logical KV page/block IDs owned by this edge for shared-prefix accounting.
    pub kv_page_refs: Vec<u32>,
    /// Monotonic logical tick of most recent access along this node.
    pub last_accessed_tick: u64,
    /// Explicit external pin count (`> 0` prevents LRU eviction).
    pub pin_count: u32,
    /// Child edges bucketed by hash of `child.tokens[0]` for O(1) lookup with exact fallback.
    children: HashMap<u64, Vec<RadixNodeId>>,
}

impl RadixNode {
    /// Returns `true` if this node is protected from LRU eviction.
    pub fn is_pinned(&self) -> bool {
        self.parent.is_none()
            || matches!(self.anchor, Some(CheckpointAnchorKind::PinnedAnchorC0))
            || self.pin_count > 0
    }

    /// Returns `true` if this node currently has no children.
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// Returns all direct child node IDs.
    pub fn child_ids(&self) -> impl Iterator<Item = RadixNodeId> + '_ {
        self.children.values().flat_map(|bucket| bucket.iter().copied())
    }
}

/// Content-hashed compressed radix prefix tree for hybrid KV + recurrent state reuse.
pub struct UnifiedRadixCache {
    nodes: Vec<Option<RadixNode>>,
    free_slots: Vec<usize>,
    root: RadixNodeId,
    block_tokens: usize,
    next_kv_page_id: u32,
    tick: u64,
    cache_hits: u64,
    cache_misses: u64,
    evictions: u64,
}

impl Default for UnifiedRadixCache {
    fn default() -> Self {
        Self::new(DEFAULT_RADIX_BLOCK_TOKENS)
    }
}

impl UnifiedRadixCache {
    /// Creates an empty [`UnifiedRadixCache`] with the given logical KV page `block_tokens` granularity.
    pub fn new(block_tokens: usize) -> Self {
        let root_id = RadixNodeId(0);
        let root = RadixNode {
            id: root_id,
            parent: None,
            tokens: Vec::new(),
            prefix_len: 0,
            content_hash: 0,
            anchor: None,
            checkpoint_id: None,
            kv_page_refs: Vec::new(),
            last_accessed_tick: 0,
            pin_count: 1,
            children: HashMap::new(),
        };
        Self {
            nodes: vec![Some(root)],
            free_slots: Vec::new(),
            root: root_id,
            block_tokens: block_tokens.max(1),
            next_kv_page_id: 0,
            tick: 0,
            cache_hits: 0,
            cache_misses: 0,
            evictions: 0,
        }
    }

    /// Returns the root node ID.
    pub fn root(&self) -> RadixNodeId {
        self.root
    }

    /// Returns the configured KV block granularity in tokens.
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Returns a reference to `node_id` if it is live in the tree.
    pub fn node(
        &self,
        node_id: RadixNodeId,
    ) -> Option<&RadixNode> {
        self.nodes.get(node_id.0).and_then(|slot| slot.as_ref())
    }

    /// Pins `node_id`, preventing it from being evicted until matching [`Self::unpin`].
    pub fn pin(
        &mut self,
        node_id: RadixNodeId,
    ) -> bool {
        if let Some(node) = self.node_mut(node_id) {
            node.pin_count = node.pin_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Decrements `pin_count` on `node_id` (root and `PinnedAnchorC0` remain protected).
    pub fn unpin(
        &mut self,
        node_id: RadixNodeId,
    ) -> bool {
        if let Some(node) = self.node_mut(node_id) {
            if node.parent.is_some() {
                node.pin_count = node.pin_count.saturating_sub(1);
            }
            true
        } else {
            false
        }
    }

    /// Collects all logical KV page IDs along the path from `root` to `node_id` (inclusive).
    pub fn collect_kv_pages(
        &self,
        node_id: RadixNodeId,
    ) -> Vec<u32> {
        let mut chain = Vec::new();
        let mut cursor = Some(node_id);
        while let Some(id) = cursor {
            let Some(node) = self.node(id) else {
                break;
            };
            chain.push(id);
            cursor = node.parent;
        }
        let mut pages = Vec::new();
        for id in chain.into_iter().rev() {
            if let Some(node) = self.node(id) {
                pages.extend_from_slice(&node.kv_page_refs);
            }
        }
        pages
    }

    /// Inserts `tokens` into the radix tree, attaching optional `anchor` and `checkpoint_id`
    /// at the terminal node (`tokens.len()`).
    ///
    /// Automatically splits existing edges on divergence and marks newly created divergence
    /// points as [`CheckpointAnchorKind::BranchJunction`] without moving downstream checkpoints
    /// upward.
    pub fn insert_prefix(
        &mut self,
        tokens: &[u64],
        anchor: Option<CheckpointAnchorKind>,
        checkpoint_id: Option<CheckpointId>,
    ) -> RadixMatch {
        self.insert_prefix_displacing(tokens, anchor, checkpoint_id).0
    }

    /// Like [`Self::insert_prefix`], but also returns the [`CheckpointId`] that was displaced
    /// from the terminal node (if the node already carried a different checkpoint).
    ///
    /// The caller owns the displaced checkpoint's resources (records, Tier 1/Tier 2 slots) and
    /// must release them, otherwise they are orphaned.
    pub fn insert_prefix_displacing(
        &mut self,
        tokens: &[u64],
        anchor: Option<CheckpointAnchorKind>,
        checkpoint_id: Option<CheckpointId>,
    ) -> (RadixMatch, Option<CheckpointId>) {
        let mut displaced = None;
        let matched = self.insert_prefix_inner(tokens, anchor, checkpoint_id, &mut displaced);
        (matched, displaced)
    }

    fn insert_prefix_inner(
        &mut self,
        tokens: &[u64],
        anchor: Option<CheckpointAnchorKind>,
        checkpoint_id: Option<CheckpointId>,
        displaced: &mut Option<CheckpointId>,
    ) -> RadixMatch {
        let now = self.next_tick();
        if tokens.is_empty() {
            if let Some(root) = self.node_mut(self.root) {
                root.last_accessed_tick = now;
                if anchor.is_some() {
                    root.anchor = anchor;
                }
                if checkpoint_id.is_some() {
                    if root.checkpoint_id != checkpoint_id {
                        *displaced = root.checkpoint_id;
                    }
                    root.checkpoint_id = checkpoint_id;
                }
            }
            return self.build_match(0, self.root);
        }

        let mut curr = self.root;
        let mut pos = 0usize;

        while pos < tokens.len() {
            if let Some(node) = self.node_mut(curr) {
                node.last_accessed_tick = now;
            }
            let remaining = &tokens[pos..];
            let Some(child_id) = self.find_child_starting_with(curr, remaining[0]) else {
                let leaf_id = self.alloc_node(curr, remaining, pos, anchor, checkpoint_id, now);
                self.attach_child(curr, remaining[0], leaf_id);
                return self.build_match(tokens.len(), leaf_id);
            };

            let lcp = {
                let child = self.node(child_id).expect("live child");
                common_prefix_len(&child.tokens, remaining)
            };
            let child_len = self.node(child_id).expect("live child").tokens.len();

            if lcp < child_len {
                // Split `child_id` at `lcp`. If we still have diverging suffix tokens, the
                // split point is a BranchJunction; otherwise `remaining` ends right at `lcp`.
                let is_divergence = lcp < remaining.len();
                let mid_anchor = if is_divergence {
                    Some(CheckpointAnchorKind::BranchJunction)
                } else {
                    anchor
                };
                let mid_ckpt = if is_divergence {
                    None
                } else {
                    checkpoint_id
                };
                let mid_id = self.split_edge(child_id, lcp, pos, mid_anchor, mid_ckpt, now);

                if !is_divergence {
                    return self.build_match(tokens.len(), mid_id);
                }

                let branch_tokens = &remaining[lcp..];
                let branch_id = self.alloc_node(mid_id, branch_tokens, pos + lcp, anchor, checkpoint_id, now);
                self.attach_child(mid_id, branch_tokens[0], branch_id);
                return self.build_match(tokens.len(), branch_id);
            }

            // Full edge match (`lcp == child_len`).
            pos += child_len;
            curr = child_id;
            if let Some(node) = self.node_mut(curr) {
                node.last_accessed_tick = now;
                if pos == tokens.len() {
                    if let Some(new_anchor) = anchor {
                        // Never downgrade a pinned C0 anchor implicitly.
                        if !matches!(node.anchor, Some(CheckpointAnchorKind::PinnedAnchorC0)) {
                            node.anchor = Some(new_anchor);
                        }
                    }
                    if checkpoint_id.is_some() {
                        if node.checkpoint_id != checkpoint_id {
                            *displaced = node.checkpoint_id;
                        }
                        node.checkpoint_id = checkpoint_id;
                    }
                }
            }
        }

        self.build_match(tokens.len(), curr)
    }

    /// Matches the longest prefix of `tokens` present in the tree and locates the nearest
    /// ancestor checkpoint at or before the divergence point.
    ///
    /// Crucially, if matching stops partway through an edge, `matched_node` is that edge's
    /// parent (the deepest fully matched node), so `nearest_checkpoint_id` never points to a
    /// future checkpoint past uncheckpointed/diverged tokens.
    pub fn match_prefix(
        &mut self,
        tokens: &[u64],
    ) -> RadixMatch {
        let now = self.next_tick();
        if let Some(root) = self.node_mut(self.root) {
            root.last_accessed_tick = now;
        }
        if tokens.is_empty() {
            self.cache_misses += 1;
            return self.build_match(0, self.root);
        }

        let mut curr = self.root;
        let mut pos = 0usize;

        while pos < tokens.len() {
            let remaining = &tokens[pos..];
            let Some(child_id) = self.find_child_starting_with(curr, remaining[0]) else {
                break;
            };
            let (lcp, child_len) = {
                let child = self.node(child_id).expect("live child");
                (common_prefix_len(&child.tokens, remaining), child.tokens.len())
            };
            pos += lcp;
            if lcp < child_len {
                // Partial edge match: `curr` remains the deepest fully matched node.
                break;
            }
            curr = child_id;
            if let Some(node) = self.node_mut(curr) {
                node.last_accessed_tick = now;
            }
        }

        if pos > 0 {
            self.cache_hits += 1;
        } else {
            self.cache_misses += 1;
        }
        self.build_match(pos, curr)
    }

    /// Splits an existing edge at the end of the matched prefix of `tokens` (if inside an edge)
    /// and marks the junction node with [`CheckpointAnchorKind::BranchJunction`] when appropriate.
    pub fn split_at_divergence(
        &mut self,
        tokens: &[u64],
    ) -> RadixMatch {
        let now = self.next_tick();
        if tokens.is_empty() {
            return self.build_match(0, self.root);
        }

        let mut curr = self.root;
        let mut pos = 0usize;

        while pos < tokens.len() {
            if let Some(node) = self.node_mut(curr) {
                node.last_accessed_tick = now;
            }
            let remaining = &tokens[pos..];
            let Some(child_id) = self.find_child_starting_with(curr, remaining[0]) else {
                break;
            };
            let (lcp, child_len) = {
                let child = self.node(child_id).expect("live child");
                (common_prefix_len(&child.tokens, remaining), child.tokens.len())
            };
            if lcp < child_len {
                let junction_id = self.split_edge(
                    child_id,
                    lcp,
                    pos,
                    Some(CheckpointAnchorKind::BranchJunction),
                    None,
                    now,
                );
                return self.build_match(pos + lcp, junction_id);
            }
            pos += child_len;
            curr = child_id;
        }

        if curr != self.root
            && let Some(node) = self.node_mut(curr)
        {
            node.last_accessed_tick = now;
            if node.anchor.is_none() {
                node.anchor = Some(CheckpointAnchorKind::BranchJunction);
            }
        }
        self.build_match(pos, curr)
    }

    /// Evicts least-recently-used unpinned leaf nodes until at most `max_nodes` live nodes
    /// remain (or no evictable unpinned leaves remain), returning evicted [`CheckpointId`]s.
    ///
    /// Root, [`CheckpointAnchorKind::PinnedAnchorC0`], and nodes with `pin_count > 0` (as well
    /// as their ancestors) are never evicted.
    pub fn evict_lru_except_pinned(
        &mut self,
        max_nodes: usize,
    ) -> Vec<CheckpointId> {
        let target = max_nodes.max(1);
        let mut evicted_checkpoints = Vec::new();

        while self.live_node_count() > target {
            let victim = self
                .nodes
                .iter()
                .flatten()
                .filter(|node| node.is_leaf() && !node.is_pinned())
                .min_by_key(|node| (node.last_accessed_tick, node.id.0))
                .map(|node| node.id);

            let Some(victim_id) = victim else {
                break;
            };
            if let Some(ckpt_id) = self.remove_leaf(victim_id) {
                evicted_checkpoints.push(ckpt_id);
            }
        }

        evicted_checkpoints
    }

    /// Returns the checkpoint (and node anchor) attached exactly at the node ending at `tokens`,
    /// without touching LRU ticks. `None` if `tokens` does not end on a node boundary.
    pub fn checkpoint_at(
        &self,
        tokens: &[u64],
    ) -> Option<(CheckpointId, Option<CheckpointAnchorKind>)> {
        let mut curr = self.root;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let child_id = self.find_child_starting_with(curr, tokens[pos])?;
            let child = self.node(child_id)?;
            if tokens.len() - pos < child.tokens.len() || child.tokens[..] != tokens[pos..pos + child.tokens.len()] {
                return None;
            }
            pos += child.tokens.len();
            curr = child_id;
        }
        let node = self.node(curr)?;
        node.checkpoint_id.map(|id| (id, node.anchor))
    }

    /// Returns all checkpoints on unpinned nodes ordered least-recently-used first.
    pub fn lru_unpinned_checkpoints(&self) -> Vec<CheckpointId> {
        let mut found: Vec<(u64, usize, CheckpointId)> = self
            .nodes
            .iter()
            .flatten()
            .filter(|node| !node.is_pinned())
            .filter_map(|node| node.checkpoint_id.map(|id| (node.last_accessed_tick, node.id.0, id)))
            .collect();
        found.sort_unstable();
        found.into_iter().map(|(_, _, id)| id).collect()
    }

    /// Detaches checkpoint `id` from its node (clearing a `PinnedAnchorC0` anchor, since the
    /// anchored checkpoint no longer exists) and prunes any now-empty unpinned leaf chain.
    ///
    /// Returns `true` if `id` was attached to a node.
    pub fn remove_checkpoint(
        &mut self,
        id: CheckpointId,
    ) -> bool {
        let Some(node_id) = self.nodes.iter().flatten().find(|n| n.checkpoint_id == Some(id)).map(|n| n.id) else {
            return false;
        };
        if let Some(node) = self.node_mut(node_id) {
            node.checkpoint_id = None;
            if matches!(node.anchor, Some(CheckpointAnchorKind::PinnedAnchorC0)) {
                node.anchor = None;
            }
        }
        let mut cursor = Some(node_id);
        while let Some(cur) = cursor {
            let Some(node) = self.node(cur) else {
                break;
            };
            if node.checkpoint_id.is_some() {
                break;
            }
            let parent = node.parent;
            // No-op (and node stays live) unless `cur` is an unpinned leaf.
            let _ = self.remove_leaf(cur);
            if self.node(cur).is_some() {
                break;
            }
            cursor = parent;
        }
        true
    }

    /// Frees structural nodes that no longer carry a checkpoint: prunes unpinned checkpoint-less
    /// leaves and merges unpinned checkpoint-less single-child nodes into their child (edge
    /// tokens and KV page refs are concatenated, so prefix matching is unaffected).
    ///
    /// Returns the number of nodes freed.
    pub fn compact_checkpointless_nodes(&mut self) -> usize {
        let mut freed = 0usize;
        loop {
            let mut changed = false;
            let ids: Vec<RadixNodeId> = self.nodes.iter().flatten().map(|n| n.id).collect();
            for id in ids {
                let Some(node) = self.node(id) else {
                    continue;
                };
                if node.parent.is_none() || node.checkpoint_id.is_some() || node.is_pinned() {
                    continue;
                }
                if node.is_leaf() {
                    let _ = self.remove_leaf(id);
                    if self.node(id).is_none() {
                        freed += 1;
                        changed = true;
                    }
                    continue;
                }
                let only_child = {
                    let mut kids = node.child_ids();
                    match (kids.next(), kids.next()) {
                        (Some(child_id), None) => Some(child_id),
                        _ => None,
                    }
                };
                let Some(child_id) = only_child else {
                    continue;
                };
                self.merge_into_child(id, child_id);
                freed += 1;
                changed = true;
            }
            if !changed {
                return freed;
            }
        }
    }

    /// Merges `parent_id` (non-root, single child `child_id`) into the child and frees the parent slot.
    fn merge_into_child(
        &mut self,
        parent_id: RadixNodeId,
        child_id: RadixNodeId,
    ) {
        let Some((grand_id, mut tokens, mut pages)) = self
            .node(parent_id)
            .and_then(|p| p.parent.map(|g| (g, p.tokens.clone(), p.kv_page_refs.clone())))
        else {
            return;
        };
        let first_tok = tokens[0];
        self.detach_child(grand_id, first_tok, parent_id);
        if let Some(child) = self.node_mut(child_id) {
            child.parent = Some(grand_id);
            tokens.extend_from_slice(&child.tokens);
            child.tokens = tokens;
            pages.extend_from_slice(&child.kv_page_refs);
            child.kv_page_refs = pages;
        }
        self.attach_child(grand_id, first_tok, child_id);
        self.nodes[parent_id.0] = None;
        self.free_slots.push(parent_id.0);
    }

    /// Returns aggregate cache occupancy and hit/eviction counters.
    pub fn stats(&self) -> RadixCacheStats {
        let mut stats = RadixCacheStats {
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            evictions: self.evictions,
            ..Default::default()
        };
        for node in self.nodes.iter().flatten() {
            stats.total_nodes += 1;
            if node.is_leaf() {
                stats.leaf_nodes += 1;
            }
            if node.is_pinned() && node.parent.is_some() {
                stats.pinned_nodes += 1;
            }
            if node.checkpoint_id.is_some() {
                stats.checkpointed_nodes += 1;
            }
            stats.total_cached_tokens += node.tokens.len();
            stats.total_kv_page_refs += node.kv_page_refs.len();
        }
        stats
    }

    fn live_node_count(&self) -> usize {
        self.nodes.iter().filter(|slot| slot.is_some()).count()
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn node_mut(
        &mut self,
        node_id: RadixNodeId,
    ) -> Option<&mut RadixNode> {
        self.nodes.get_mut(node_id.0).and_then(|slot| slot.as_mut())
    }

    fn find_child_starting_with(
        &self,
        parent_id: RadixNodeId,
        first_token: u64,
    ) -> Option<RadixNodeId> {
        let parent = self.node(parent_id)?;
        let edge_hash = hash_edge_token(first_token);
        let bucket = parent.children.get(&edge_hash)?;
        for &child_id in bucket {
            if let Some(child) = self.node(child_id)
                && child.tokens.first().copied() == Some(first_token)
            {
                return Some(child_id);
            }
        }
        None
    }

    fn attach_child(
        &mut self,
        parent_id: RadixNodeId,
        first_token: u64,
        child_id: RadixNodeId,
    ) {
        let edge_hash = hash_edge_token(first_token);
        if let Some(parent) = self.node_mut(parent_id) {
            parent.children.entry(edge_hash).or_default().push(child_id);
        }
    }

    fn detach_child(
        &mut self,
        parent_id: RadixNodeId,
        first_token: u64,
        child_id: RadixNodeId,
    ) {
        let edge_hash = hash_edge_token(first_token);
        if let Some(parent) = self.node_mut(parent_id)
            && let Some(bucket) = parent.children.get_mut(&edge_hash)
        {
            bucket.retain(|&id| id != child_id);
            if bucket.is_empty() {
                parent.children.remove(&edge_hash);
            }
        }
    }

    fn alloc_kv_pages_for_span(
        &mut self,
        start_prefix_len: usize,
        end_prefix_len: usize,
    ) -> Vec<u32> {
        let count = (end_prefix_len / self.block_tokens).saturating_sub(start_prefix_len / self.block_tokens);
        let mut pages = Vec::with_capacity(count);
        for _ in 0..count {
            pages.push(self.next_kv_page_id);
            self.next_kv_page_id = self.next_kv_page_id.wrapping_add(1);
        }
        pages
    }

    fn alloc_node_with_pages(
        &mut self,
        parent_id: RadixNodeId,
        tokens: Vec<u64>,
        start_prefix_len: usize,
        anchor: Option<CheckpointAnchorKind>,
        checkpoint_id: Option<CheckpointId>,
        kv_page_refs: Vec<u32>,
        tick: u64,
    ) -> RadixNodeId {
        let parent_hash = self.node(parent_id).map_or(0, |p| p.content_hash);
        let content_hash = hash_tokens_u64(parent_hash, &tokens);
        let prefix_len = (start_prefix_len + tokens.len()) as u32;
        let idx = self.free_slots.pop().unwrap_or_else(|| {
            self.nodes.push(None);
            self.nodes.len() - 1
        });
        let id = RadixNodeId(idx);
        self.nodes[idx] = Some(RadixNode {
            id,
            parent: Some(parent_id),
            tokens,
            prefix_len,
            content_hash,
            anchor,
            checkpoint_id,
            kv_page_refs,
            last_accessed_tick: tick,
            pin_count: 0,
            children: HashMap::new(),
        });
        id
    }

    fn alloc_node(
        &mut self,
        parent_id: RadixNodeId,
        tokens: &[u64],
        start_prefix_len: usize,
        anchor: Option<CheckpointAnchorKind>,
        checkpoint_id: Option<CheckpointId>,
        tick: u64,
    ) -> RadixNodeId {
        let pages = self.alloc_kv_pages_for_span(start_prefix_len, start_prefix_len + tokens.len());
        self.alloc_node_with_pages(
            parent_id,
            tokens.to_vec(),
            start_prefix_len,
            anchor,
            checkpoint_id,
            pages,
            tick,
        )
    }

    /// Splits `child_id` at edge offset `split_at` (`0 < split_at < child.tokens.len()`).
    ///
    /// The newly inserted intermediate node takes `tokens[..split_at]` and becomes `child_id`'s
    /// parent; `child_id` retains its `anchor`, `checkpoint_id`, `pin_count`, and subtree.
    fn split_edge(
        &mut self,
        child_id: RadixNodeId,
        split_at: usize,
        parent_prefix_len: usize,
        mid_anchor: Option<CheckpointAnchorKind>,
        mid_checkpoint_id: Option<CheckpointId>,
        tick: u64,
    ) -> RadixNodeId {
        let (parent_id, old_tokens, old_pages, old_first_tok) = {
            let child = self.node(child_id).expect("live child to split");
            let parent_id = child.parent.expect("non-root child");
            (parent_id, child.tokens.clone(), child.kv_page_refs.clone(), child.tokens[0])
        };
        debug_assert!(split_at > 0 && split_at < old_tokens.len());

        let mid_prefix_len = parent_prefix_len + split_at;
        let mid_page_count = ((mid_prefix_len / self.block_tokens)
            .saturating_sub(parent_prefix_len / self.block_tokens))
        .min(old_pages.len());

        let mid_pages = old_pages[..mid_page_count].to_vec();
        let tail_pages = old_pages[mid_page_count..].to_vec();
        let mid_tokens = old_tokens[..split_at].to_vec();
        let tail_tokens = old_tokens[split_at..].to_vec();
        let tail_first_tok = tail_tokens[0];

        self.detach_child(parent_id, old_first_tok, child_id);
        let mid_id = self.alloc_node_with_pages(
            parent_id,
            mid_tokens,
            parent_prefix_len,
            mid_anchor,
            mid_checkpoint_id,
            mid_pages,
            tick,
        );
        self.attach_child(parent_id, old_first_tok, mid_id);

        if let Some(child) = self.node_mut(child_id) {
            child.parent = Some(mid_id);
            child.tokens = tail_tokens;
            child.kv_page_refs = tail_pages;
        }
        self.attach_child(mid_id, tail_first_tok, child_id);

        mid_id
    }

    fn remove_leaf(
        &mut self,
        leaf_id: RadixNodeId,
    ) -> Option<CheckpointId> {
        let (parent_id, first_tok, checkpoint_id) = {
            let leaf = self.node(leaf_id)?;
            if !leaf.is_leaf() || leaf.is_pinned() {
                return None;
            }
            (leaf.parent?, leaf.tokens[0], leaf.checkpoint_id)
        };
        self.detach_child(parent_id, first_tok, leaf_id);
        self.nodes[leaf_id.0] = None;
        self.free_slots.push(leaf_id.0);
        self.evictions += 1;
        checkpoint_id
    }

    fn build_match(
        &self,
        matched_tokens: usize,
        matched_node: RadixNodeId,
    ) -> RadixMatch {
        let mut cursor = Some(matched_node);
        while let Some(node_id) = cursor {
            let Some(node) = self.node(node_id) else {
                break;
            };
            if let Some(ckpt_id) = node.checkpoint_id {
                let ckpt_len = node.prefix_len as usize;
                return RadixMatch {
                    matched_tokens,
                    matched_node,
                    nearest_checkpoint_id: Some(ckpt_id),
                    checkpoint_token_len: ckpt_len,
                    replay_tokens_start: ckpt_len,
                };
            }
            cursor = node.parent;
        }

        RadixMatch {
            matched_tokens,
            matched_node,
            nearest_checkpoint_id: None,
            checkpoint_token_len: 0,
            replay_tokens_start: 0,
        }
    }
}

#[inline]
fn common_prefix_len(
    a: &[u64],
    b: &[u64],
) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[inline]
fn hash_edge_token(token: u64) -> u64 {
    hash_tokens_u64(0x9e37_79b9_7f4a_7c15, &[token])
}

#[inline]
fn hash_tokens_u64(
    seed: u64,
    tokens: &[u64],
) -> u64 {
    #[cfg(all(
        feature = "metal",
        any(target_os = "macos", target_os = "ios", target_os = "tvos", target_os = "visionos")
    ))]
    {
        let bytes = bytemuck::cast_slice(tokens);
        xxhash_rust::xxh3::xxh3_64_with_seed(bytes, seed)
    }
    #[cfg(not(all(
        feature = "metal",
        any(target_os = "macos", target_os = "ios", target_os = "tvos", target_os = "visionos")
    )))]
    {
        let mut h = seed ^ (tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &tok in tokens {
            let mut z = tok.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            h = h.rotate_left(27) ^ z;
            h = h.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        h ^ (h >> 33)
    }
}
