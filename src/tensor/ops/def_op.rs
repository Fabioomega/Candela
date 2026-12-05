#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

// TODO: Design some way to fuse arbitrary combinations of ops
// without handling it at the runtime, because it would be annoying.
// Maybe macros?
#[derive(Clone, Debug, PartialEq)]
pub enum OpKindScalar<T> {
    AxBy(T, T),
    Exp,
    Ln,
    Log2,
    Recip, // (1 / y)
    ReLU,
    Tanh,
    // TODO: Sigmoid,
}

#[derive(Clone, Debug, PartialEq)]
pub enum References {
    NoOp,
    View,
    Slice,
    Transpose,
    TransposeAxes,
    Broadcast,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Elementwise<T> {
    ScalarOp(OpKindScalar<T>),
    FusedScalar(Box<[OpKindScalar<T>]>),
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reduction {
    Sum,
    SumAxis(isize, bool),
    Mean,
    MeanAxis(isize, bool),
    Max,
    MaxAxis(isize, bool),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Contraction<T> {
    MatMul(T),             // a*(A @ B)
    MatMulSum(T, T, Sign), // a*(A @ B) +/- b * C
}

#[derive(Clone, Debug, PartialEq)]
pub enum Transform {
    AsContiguous,
    Clone,
    Compact,
}

#[derive(Clone, Debug, PartialEq)]
pub enum OpKind<T> {
    References(References),
    Elementwise { arity: u8, e: Elementwise<T> },
    Reduction(Reduction),
    Contraction(Contraction<T>),
    Transform(Transform),
}

impl<T> OpKind<T> {
    pub fn as_str(&self) -> &'static str {
        match self {
            OpKind::References(view) => match view {
                References::NoOp => "NoOp",
                References::View => "View",
                References::Slice => "Slice",
                References::Transpose => "Transpose",
                References::TransposeAxes => "TransposeAxes",
                References::Broadcast => "Broadcast",
            },
            OpKind::Elementwise { e, .. } => match e {
                Elementwise::ScalarOp(_) => "ScalarOp",
                Elementwise::FusedScalar(_) => "FusedScalar",
                Elementwise::Mul => "Mul",
                Elementwise::Div => "Div",
                Elementwise::Add => "Add",
                Elementwise::Sub => "Sub",
            },
            OpKind::Reduction(red) => match red {
                Reduction::Sum => "Sum",
                Reduction::SumAxis(_, _) => "SumAxis",
                Reduction::Max => "Max",
                Reduction::MaxAxis(_, _) => "MaxAxis",
                Reduction::Mean => "Mean",
                Reduction::MeanAxis(_, _) => "MeanAxis",
            },
            OpKind::Contraction(mat) => match mat {
                Contraction::MatMul(_) => "MatMul",
                Contraction::MatMulSum(_, _, _) => "MatMulSum",
            },
            OpKind::Transform(trans) => match trans {
                Transform::AsContiguous => "AsContiguous",
                Transform::Clone => "Copy",
                Transform::Compact => "Compact",
            },
        }
    }
}
