use luffy::lang::error::ErrorKind;
use luffy::lang::interp::run;
use luffy::lang::parser;
use luffy::tensor::{FloatTensor, IntTensor, TensorDevice};
use luffy::types::infer_program;

#[test]
fn luffy_tensor_ops_and_backward_end_to_end() {
    let source = "\
def forward_step(w: Float[3, 2], ids: Int[1, 2], gamma: Float[2], proj: Float[2, 3]) -> Float[2, 3]:
    emb = embedding(w, ids)
    normed = layer_norm(emb, gamma)
    flat = normed.reshape([2, 2])
    logits = matmul(flat, proj)
    return logits

w = tensor([[0.2, -0.4], [0.6, 0.8], [-0.1, 0.3]], requires_grad=True)
ids = int_tensor([[0, 2]])
gamma = ones([2], requires_grad=True)
proj = tensor([[0.5, -0.2, 0.3], [0.7, -0.4, 0.1]], requires_grad=True)
bias = tensor([[0.1, 0.2, -0.1]], requires_grad=True)

logits = forward_step(w, ids, gamma, proj) + bias
probs = softmax(logits, -1)
targets = int_tensor([1, 2])
loss = cross_entropy(logits, targets)
grads = loss.backward()

g_proj = grads.grad(proj)
g_bias = grads.grad(bias)
g_w = grads.grad(w)

print(probs.shape())
print(g_proj.shape())
print(g_bias.tolist())
print(g_w.shape())
";
    let output = run(source).expect("tensor program should execute cleanly");
    let lines: Vec<&str> = output.lines().collect();
    assert_eq!(lines.len(), 4, "output: {output}");
    assert_eq!(lines[0], "[2, 3]");
    assert_eq!(lines[1], "[2, 3]");
    assert_eq!(lines[3], "[3, 2]");
    assert!(lines[2].starts_with("[[") && lines[2].ends_with("]]"));
}

#[test]
fn compile_time_shape_and_annotation_errors_stop_before_running() {
    let bad_matmul = "\
print(\"should not run\")
a = zeros([2, 3])
b = zeros([4, 2])
c = matmul(a, b)
";
    let err = run(bad_matmul).expect_err("matmul shape mismatch must fail");
    assert_eq!(err.kind, ErrorKind::Type);
    let rendered = err.render(bad_matmul);
    assert!(rendered.contains("matmul inner dimension mismatch"));
    assert!(rendered.contains("line 4"));
    assert!(rendered.contains("fix:"));

    let bad_ann = "\
def project(x: Float[batch, dim], w: Float[dim, out]) -> Float[batch, out]:
    return matmul(x, w)

bad = project(zeros([2, 3]), zeros([4, 5]))
";
    let err = run(bad_ann).expect_err("symbolic dim mismatch must fail");
    assert_eq!(err.kind, ErrorKind::Type);
    assert!(err.message.contains("shape parameter 'dim' mismatch"));

    let bad_backward = "\
x = ones([2, 2])
g = backward(x)
";
    let err = run(bad_backward).expect_err("non-scalar backward must fail");
    assert_eq!(err.kind, ErrorKind::Type);
    assert!(err.message.contains("scalar tensor"));
}

#[test]
fn type_inference_handles_annotated_and_unannotated_functions() {
    let source = "\
x: Float[2, 2] = ones([2, 2])
y = zeros([2, 2])
z = x + y

def sum_pair(a, b):
    return a + b

total = sum_pair(3, 4)
";
    let program = parser::parse(source).unwrap();
    let report = infer_program(&program).unwrap();
    assert_eq!(report.globals.get("z").unwrap().to_string(), "Float[2, 2]");
    assert_eq!(report.globals.get("total").unwrap().to_string(), "any");
}

fn check_fd_grad(base: &[f32], analytic: &[f32], eval_fn: impl Fn(&[f32]) -> f32, op_name: &str) {
    let eps = 1e-3f32;
    assert_eq!(base.len(), analytic.len());
    for i in 0..base.len() {
        let mut plus = base.to_vec();
        plus[i] += eps;
        let mut minus = base.to_vec();
        minus[i] -= eps;
        let num = (eval_fn(&plus) - eval_fn(&minus)) / (2.0 * eps);
        let tol = 2e-3 + 2e-3 * num.abs();
        assert!(
            (analytic[i] - num).abs() <= tol,
            "{op_name} grad mismatch at {i}: analytic={} numeric={num}",
            analytic[i]
        );
    }
}

#[test]
fn each_phase3_op_gradients_match_numerical_derivatives() {
    let dev = TensorDevice::cpu_autodiff();

    // 1. softmax weighted loss
    let x_data = vec![0.3, -0.7, 1.2, -0.4, 0.5, 0.1];
    let x = FloatTensor::from_f32(x_data.clone(), &[2, 3], true, &dev).unwrap();
    let w =
        FloatTensor::from_f32(vec![1.0, 2.0, -1.0, 0.5, -0.5, 1.5], &[2, 3], false, &dev).unwrap();
    // Use matmul with identity-like projection via cross-sum: softmax -> add(0) -> matmul
    let s = x.softmax(-1).unwrap();
    let proj = FloatTensor::from_f32(vec![1.0, 0.5, -1.0], &[3, 1], false, &dev).unwrap();
    let loss = s.matmul(&proj).unwrap().sum();
    let gx = loss
        .backward()
        .unwrap()
        .grad(&x)
        .unwrap()
        .unwrap()
        .to_vec()
        .unwrap();
    check_fd_grad(
        &x_data,
        &gx,
        |vals| {
            let d = TensorDevice::cpu_eval();
            let xt = FloatTensor::from_f32(vals.to_vec(), &[2, 3], false, &d).unwrap();
            let pr = FloatTensor::from_f32(vec![1.0, 0.5, -1.0], &[3, 1], false, &d).unwrap();
            xt.softmax(-1)
                .unwrap()
                .matmul(&pr)
                .unwrap()
                .sum()
                .to_vec()
                .unwrap()[0]
        },
        "softmax",
    );
    let _ = w;

    // 2. layer_norm
    let ln_in_data = vec![0.2, -0.5, 1.1, -0.3, 0.8, 0.4];
    let ln_in = FloatTensor::from_f32(ln_in_data.clone(), &[2, 3], true, &dev).unwrap();
    let gamma = FloatTensor::from_f32(vec![1.2, 0.8, 1.5], &[3], true, &dev).unwrap();
    let beta = FloatTensor::from_f32(vec![0.1, -0.2, 0.3], &[3], true, &dev).unwrap();
    let ln_proj = FloatTensor::from_f32(vec![0.4, -0.6, 1.1], &[3, 1], false, &dev).unwrap();
    let ln_loss = ln_in
        .layer_norm(&gamma, Some(&beta), 1e-5)
        .unwrap()
        .matmul(&ln_proj)
        .unwrap()
        .sum();
    let g_ln = ln_loss
        .backward()
        .unwrap()
        .grad(&ln_in)
        .unwrap()
        .unwrap()
        .to_vec()
        .unwrap();
    check_fd_grad(
        &ln_in_data,
        &g_ln,
        |vals| {
            let d = TensorDevice::cpu_eval();
            let xt = FloatTensor::from_f32(vals.to_vec(), &[2, 3], false, &d).unwrap();
            let ga = FloatTensor::from_f32(vec![1.2, 0.8, 1.5], &[3], false, &d).unwrap();
            let be = FloatTensor::from_f32(vec![0.1, -0.2, 0.3], &[3], false, &d).unwrap();
            let pr = FloatTensor::from_f32(vec![0.4, -0.6, 1.1], &[3, 1], false, &d).unwrap();
            xt.layer_norm(&ga, Some(&be), 1e-5)
                .unwrap()
                .matmul(&pr)
                .unwrap()
                .sum()
                .to_vec()
                .unwrap()[0]
        },
        "layer_norm",
    );

    // 3. cross_entropy
    let logits_data = vec![0.4, -0.2, 1.3, -0.5, 0.9, 0.1];
    let logits = FloatTensor::from_f32(logits_data.clone(), &[2, 3], true, &dev).unwrap();
    let targets = IntTensor::from_i32(vec![2, 1], &[2], &dev).unwrap();
    let ce_loss = FloatTensor::cross_entropy(&logits, &targets).unwrap();
    let g_logits = ce_loss
        .backward()
        .unwrap()
        .grad(&logits)
        .unwrap()
        .unwrap()
        .to_vec()
        .unwrap();
    check_fd_grad(
        &logits_data,
        &g_logits,
        |vals| {
            let d = TensorDevice::cpu_eval();
            let lg = FloatTensor::from_f32(vals.to_vec(), &[2, 3], false, &d).unwrap();
            let tg = IntTensor::from_i32(vec![2, 1], &[2], &d).unwrap();
            FloatTensor::cross_entropy(&lg, &tg)
                .unwrap()
                .to_vec()
                .unwrap()[0]
        },
        "cross_entropy",
    );
}
