use fx_hash::{FxHashMap, FxHashMapExt};

use crate::tensor::planner::lower::{InstrId, InstrPos, Plan};

#[derive(Default, Clone)]
pub struct Lifetime {
    pub start: InstrPos,
    pub end: InstrPos,
}

impl Lifetime {
    pub fn is_last_read(&self, cur: InstrPos) -> bool {
        cur == self.end
    }

    pub fn once(cur: InstrPos) -> Self {
        Self {
            start: cur,
            end: cur,
        }
    }
}

#[inline]
fn instr_update_lifetimes(
    cur: InstrPos,
    inputs: &[InstrId],
    lifetimes: &mut FxHashMap<InstrId, Lifetime>,
) {
    inputs.iter().for_each(|inp| {
        let lifetime = lifetimes
            .get_mut(inp)
            .expect("all inputs should be lowered");

        lifetime.end = cur;
    });
}

pub type InstrLifetime = FxHashMap<InstrId, Lifetime>;

pub fn compute_instr_lifetime<T>(plan: &Plan<T>) -> InstrLifetime {
    let mut instr_lifetimes: InstrLifetime = FxHashMap::new();

    for (i, instr) in plan.instr.iter().enumerate() {
        instr_lifetimes.insert(
            instr.id,
            Lifetime {
                start: InstrPos(i),
                end: InstrPos(i),
            },
        );

        instr_update_lifetimes(InstrPos(i), &instr.inputs, &mut instr_lifetimes);
    }

    // let root = plan.root_id;
    // instr_lifetimes.get_mut(&root).unwrap().end = usize::MAX;

    instr_lifetimes
}
