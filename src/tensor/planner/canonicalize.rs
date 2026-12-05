use fx_hash::{FxHashMap, FxHashMapExt};
use typed_index_collections::TiVec;

use crate::tensor::ops::def_op::{OpKind, References, Transform};
use crate::tensor::planner::lower::{Instr, InstrId, InstrKind, InstrPos, NULL_POS, Plan};

pub struct AliasMap {
    takeover: FxHashMap<InstrId, InstrId>,
    alias: FxHashMap<InstrId, InstrId>,
}

impl AliasMap {
    pub fn new() -> Self {
        Self {
            takeover: FxHashMap::new(),
            alias: FxHashMap::new(),
        }
    }

    #[inline]
    pub fn resolve_takeover(&self, alias: &InstrId) -> InstrId {
        *self.takeover.get(alias).unwrap_or(alias)
    }

    #[inline]
    pub fn resolve_alias(&self, alias: &InstrId) -> InstrId {
        *self.alias.get(alias).unwrap_or(alias)
    }

    #[inline]
    pub fn takeover(&mut self, loser: InstrId, claimer: InstrId) {
        self.takeover.insert(loser, claimer);
    }

    #[inline]
    pub fn alias(&mut self, origin: InstrId, target: InstrId) {
        self.alias.insert(origin, target);
    }
}

enum AliasKind {
    Alias,
    Takeover,
    Skip,
}

fn classify<T>(
    instr: &Instr<T>,
    instrs: &TiVec<InstrPos, Instr<T>>,
    id2pos: &TiVec<InstrId, InstrPos>,
) -> AliasKind {
    match &instr.kind {
        InstrKind::Op(OpKind::References(References::NoOp)) => AliasKind::Alias,
        InstrKind::Op(OpKind::Transform(Transform::AsContiguous)) => {
            let pos = id2pos[instr.inputs[0]];

            let input = &instrs[pos];
            if input.layout.is_contiguous() {
                AliasKind::Alias
            } else {
                AliasKind::Takeover
            }
        }
        _ => AliasKind::Skip,
    }
}

// Those operations require that they point towards an equivalent
// memory layout.
fn is_memory_transparent<T>(instr: &Instr<T>) -> bool {
    matches!(
        instr.kind,
        InstrKind::Op(OpKind::References(_)) | InstrKind::Cache(_, _) | InstrKind::Baked(_)
    )
}

pub fn canonicalize<T>(plan: Plan<T>) -> Plan<T> {
    let mut new_instr: TiVec<InstrPos, Instr<T>> = TiVec::with_capacity(plan.instr.len());
    let mut id2pos: TiVec<InstrId, InstrPos> = plan.id2pos;
    let mut alias_map: AliasMap = AliasMap::new();

    for mut instr in plan.instr {
        let transparent = is_memory_transparent(&instr);

        instr.inputs.iter_mut().for_each(|inp| {
            *inp = alias_map.resolve_alias(inp);
            if !transparent {
                *inp = alias_map.resolve_takeover(inp);
            }
        });

        match classify(&instr, &new_instr, &id2pos) {
            AliasKind::Alias => {
                alias_map.alias(instr.id, instr.inputs[0]);
                id2pos[instr.id] = NULL_POS;
                continue;
            }
            AliasKind::Takeover => alias_map.takeover(instr.inputs[0], instr.id),
            AliasKind::Skip => {}
        }

        id2pos[instr.id] = InstrPos(new_instr.len());
        new_instr.push(instr);
    }

    Plan {
        root_id: alias_map.resolve_alias(&plan.root_id),
        instr: new_instr,
        id2pos,
        next_id: plan.next_id,
    }
}
