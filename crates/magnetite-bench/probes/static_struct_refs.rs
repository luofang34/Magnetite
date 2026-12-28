struct Node {
    value: u32,
    next: Option<&'static Node>,
    tag: &'static str,
}

static C: Node = Node { value: 30, next: None, tag: "c" };
static B: Node = Node { value: 20, next: Some(&C), tag: "bee" };
static A: Node = Node { value: 10, next: Some(&B), tag: "a-node" };

pub fn probe(x: u32) -> u32 {
    let mut node = Some(&A);
    let mut acc = x;
    let mut steps = x % 4;
    while let Some(n) = node {
        acc = acc.wrapping_mul(31).wrapping_add(n.value ^ n.tag.len() as u32);
        if steps == 0 {
            break;
        }
        steps -= 1;
        node = n.next;
    }
    acc
}
