struct Vm {
    acc: u32,
    reg: [u32; 4],
    pc: u32,
    steps: u32,
}

fn op_load(vm: &mut Vm, arg: u32) {
    vm.acc = vm.reg[(arg & 3) as usize];
}

fn op_store(vm: &mut Vm, arg: u32) {
    vm.reg[(arg & 3) as usize] = vm.acc;
}

fn op_add(vm: &mut Vm, arg: u32) {
    vm.acc = vm.acc.wrapping_add(vm.reg[(arg & 3) as usize]).wrapping_add(arg >> 2);
}

fn op_xor_shift(vm: &mut Vm, arg: u32) {
    vm.acc ^= vm.acc << (arg & 15);
}

fn op_skip_if_odd(vm: &mut Vm, arg: u32) {
    if vm.acc & 1 == 1 {
        vm.pc = vm.pc.wrapping_add(arg & 1);
    }
}

fn op_call(vm: &mut Vm, arg: u32) {
    // One handler running another through the table.
    let inner = HANDLERS[(arg % 4) as usize];
    inner(vm, arg >> 2);
    vm.steps += 1;
}

static HANDLERS: [fn(&mut Vm, u32); 6] =
    [op_load, op_store, op_add, op_xor_shift, op_skip_if_odd, op_call];

pub fn probe(x: u32) -> u32 {
    let mut vm = Vm { acc: x, reg: [x ^ 0xffff, 3, x >> 8, 0x1234_5678], pc: 0, steps: 0 };
    let program = [
        (2u8, 1u8),
        (5, 14),
        (1, 2),
        (4, 1),
        (3, 5),
        (0, 3),
        (5, 7),
        (2, 9),
        (4, 0),
        (3, 11),
    ];
    while (vm.pc as usize) < program.len() && vm.steps < 64 {
        let (op, arg) = program[vm.pc as usize];
        vm.pc += 1;
        vm.steps += 1;
        HANDLERS[(u32::from(op).wrapping_add(x >> 28) % 6) as usize](&mut vm, u32::from(arg) ^ (x & 3));
    }
    vm.acc ^ vm.reg[1] ^ vm.reg[2].rotate_left(vm.steps & 31)
}
