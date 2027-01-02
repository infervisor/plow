"""python3 -m unittest runtime/aws/test_trace_check.py   (needs NumPy, no Neuron SDK)

`trace_check.py` on small listings in neuron-explorer's form. Times are in ns.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import trace_check as check

TABLE, TILE = 0x806000000000, 0x1ba00
FIRE = "0x8280001800"


class Listing:
    """Instructions in the order of the program, and what raised their semaphores in the run."""

    def __init__(self):
        self.list, self.raised, self.signals = [], {}, []

    def add(self, queue, start, opcode, text, length=100):
        self.list.append(dict(timestamp=start, duration=length, opcode=opcode, subgroup=queue, pc=len(self.list),
                              operands=f" {text} "))

    def vector(self, start, text, waits="", **at):
        self.add("Vector", start, "TENSOR_TENSOR", f"{waits} {text}", **at)

    def copy(self, queue, start, own, waits="", into=None, out_of=None, opcode="DMA_DIRECT2D", bound=False, ends=None,
             by="AXI", partitions=128, first=0):
        """A copy of 1 KB per partition that raises semaphore `own` by 16, at `ends`."""
        side, at = ("dst", into) if into is not None else ("src", out_of)
        pattern = f"{side}_pattern=[{check.PARTITION},1][{partitions},1]"
        self.add(queue, start, opcode, f"{waits} semaphore={own} sem_increment=16 src_elem_size=1024 "
                 f"dst_elem_size=1024 {pattern} {side}_addr_imm={TABLE + first * check.PARTITION + at:#x} "
                 + ("src_bound_reg=$R[9] " if bound else ""))
        self.signal(own, ends if ends is not None else start + 50, by)

    def signal(self, s, at, by="AXI", each=16):
        value = self.raised.get(s, 0)
        self.raised[s] = value + each
        for v in range(value + 1, value + each + 1) if by == "AXI" else [value + each]:
            self.signals.append(dict(semaphore=f"S[{s}] (q)", value=v, timestamp=at, update_source=by,
                                     update_operation_type="sem_inc"))

    def open_cases(self):
        return [(gap, kind) for gap, kind, *_ in check.too_early(check.Order(check.Trace(self.list), self.signals))[0]]


def tile(side, at=TILE, steps="1", counts="256", partitions=128):
    return f"{side}=fp32@{at:#x}[{steps}][{counts}] channels={partitions}"


class OrderOfAccesses(unittest.TestCase):
    def overtaken(self, opcode="DMA_DIRECT2D", waits_for=2):
        """A real copy out of a tile, one that is skipped behind it, and a write into the tile."""
        run = Listing()
        run.copy("Sync", 0, 1, out_of=TILE, ends=5000)
        run.copy("GpSimd", 100, 2, waits="S[1] (q)>=16", out_of=TILE, opcode=opcode, bound=True, ends=150, by="GpSimd")
        run.vector(3900, tile("dst"), waits=f"S[{waits_for}] (q)>=16")
        return run.open_cases()

    def test_a_skipped_copy_signals_before_its_own_wait(self):
        self.assertEqual(self.overtaken()[0], (-1100, "write during a read"))
        self.assertEqual(self.overtaken(waits_for=1)[1:], [])

    def test_an_indexed_copy_signals_in_order(self):
        cases = self.overtaken(opcode="DMA_INDIRECT")
        self.assertNotIn((-1100, "write during a read"), cases)

    def test_a_copy_skipped_in_this_run_comes_late_and_is_no_reader(self):
        for waits, cases in (("S[1] (q)>=16", []), ("", [(4900, "read during a write")])):
            run = Listing()
            run.copy("Sync", 5000, 1, out_of=TILE, bound=True, by="Sync")
            run.vector(0, tile("dst"), waits=waits)
            self.assertEqual(run.open_cases(), cases)

    def test_only_the_same_partitions_meet(self):
        for first, cases in ((64, []), (0, [(4950, "read during a write")])):
            run = Listing()
            run.copy("Sync", 0, 1, into=TILE, partitions=64, first=first)
            run.vector(5000, tile("src0", partitions=64) + " " + tile("dst", at=0x100))
            self.assertEqual(run.open_cases(), cases)

    def test_a_negative_stride_lies_before_its_start(self):
        for at, count in ((TILE + 1020, 1), (TILE - 4, 0)):
            run = Listing()
            run.vector(0, tile("dst"))
            run.add("GpSimd", 5000, "CAST", tile("src", at=at, steps="-1", counts="256") + " " + tile("dst", at=0x100))
            self.assertEqual(len(run.open_cases()), count)

    def test_an_exchange_ends_after_its_start(self):
        for started, count in ((True, 0), (False, 1)):
            run = Listing()
            run.vector(0, tile("dst"))
            if started:
                run.add("GpSimd", 100, "EVENT_SEMAPHORE", "S[3] (q)>=1")
                run.add("GpSimd", 200, "WRITE", f"data=0x1 size=4 dst={FIRE}")
            run.list[0]["operands"] += "S[3] (q)++ "
            run.add("Tensor", 5000, "CAST", "$S[8]>=1 " + tile("src") + " " + tile("dst", at=0x100))
            self.assertEqual(len(run.open_cases()), count)

    def test_the_compilers_own_loads_end_after_their_start(self):
        for writes, count in ((2, 0), (3, 1)):
            run = Listing()
            run.vector(0, tile("dst"))
            run.list[0]["operands"] += "S[3] (q)++ "
            run.add("Sync", 100, "EVENT_SEMAPHORE", "S[3] (q)>=1")
            for n in range(writes):
                run.add("Sync", 200 + n, "WRITE", "data=0x9 size=4 dst=0x1002084038")
            run.signal(40, 900)
            run.signal(41, 950)
            run.add("Tensor", 5000, "CAST", "S[40] (q)>=16 " + tile("src") + " " + tile("dst", at=0x100))
            run.add("Tensor", 6000, "EVENT_SEMAPHORE", "S[41] (q)>=16")
            self.assertEqual(len(run.open_cases()), count)


class KeptUntilWritten(unittest.TestCase):
    """What an indexed write to HBM reads, until it is done."""

    def verdict(self, waits_for, opcode="DMA_INDIRECT"):
        """Two writes out of two tiles; 122 us after the first one ended something overwrites its tile."""
        run = Listing()
        run.copy("Sync", 0, 1, out_of=TILE, opcode=opcode, ends=5000)
        run.copy("Sync", 10, 2, out_of=TILE + 0x800, opcode=opcode, ends=6000)
        run.vector(127000, tile("dst"), waits=f"S[{waits_for}] (q)>=16")
        return check.verdict("x.neff", run.list, run.signals, 0)[1]

    def test_a_tile_given_away_without_waiting_fails_at_any_distance(self):
        found = self.verdict(waits_for=2)
        self.assertFalse(found["passed"])
        self.assertEqual((found["writes_not_kept"], found["nearest_us"]), (1, 122.0))

    def test_a_tile_kept_until_it_is_written_passes(self):
        found = self.verdict(waits_for=1)
        self.assertEqual((found["passed"], found["writes_not_kept"], found["kinds"]), (True, 0, {}))

    def test_another_copy_passes_at_that_distance_and_is_told(self):
        found = self.verdict(waits_for=2, opcode="DMA_DIRECT2D")
        self.assertEqual((found["passed"], found["writes_not_kept"]), (True, 0))
        self.assertEqual(found["kinds"], {"write during a read: DMA_DIRECT2D to HBM, TENSOR_TENSOR":
                                          dict(pairs=1, nearest_us=122.0)})


class Slots(unittest.TestCase):
    """What writes into a tile of the experts' slots, which a skipped load leaves as it was."""
    LOAD = ("INDIRECTION mode=SRC src_elem_size=64 dst_elem_size=64 dst_table_offset_imm=0x8000 dst_table_index=7 "
            f"dst_shape=[{check.PARTITION},64,1,1][128,2,1,1]")

    def others(self, *more, clear=True, narrow=False):
        table = f"dst_elem_size=32 dst_pattern=[{check.PARTITION},1][128,1] dst_addr_imm={TABLE + 0x4000:#x}"
        product = "S[5] (Tensor)++ src=fp8e4@0x8000[1][128] dst=fp32@0x2000000[1][4]"
        run = [(0, "DMA_DIRECT2D", table), (20, "DMA_INDIRECT", self.LOAD), (30, "MATMUL", product),
               (35, "MATMUL", product), (60, "DMA_INDIRECT", self.LOAD), (70, "MATMUL", product),
               (80, "MATMUL", product.replace("[128]", "[64]") if narrow else product), *more]
        if clear:
            run.append((10, "MEMSET", "dst=int32@0x8000[1,1][32,1]"))
        # What steps over the partitions makes table 7 a name for core memory.
        listing = [dict(timestamp=t, duration=8, opcode=code, operands=f" {text} ", pc=t,
                        subgroup="Tensor" if code == "MATMUL" else "Vector") for t, code, text in run]
        loads, tiles = check.slots_written(check.Order(check.Trace(listing), []))
        self.assertEqual((loads, [(0x8000, 0x8040), (0x8040, 0x8080)]), (2, sorted(tiles)))
        found = [k for wrote in tiles.values() for k in (wrote if wrote is not None else [None])]
        listing.sort(key=lambda i: i["timestamp"])
        return sorted({None if k is None else listing[k]["timestamp"] for k in found}, key=str)

    def test_from_the_clear_to_the_last_product(self):
        write = "dst=fp32@0x8000[1,8][4,2]"
        self.assertEqual(self.others(), [])
        for at in (40, 65, 75):  # between two loads; behind the last one; between its products
            self.assertEqual(self.others((at, "COPY", write)), [at])
        self.assertEqual(self.others((5, "COPY", write)), [])
        for waits, found in (("S[5] (Tensor)>=4 ", []), ("", [90])):
            self.assertEqual(self.others((90, "COPY", waits + write)), found)

    def test_a_write_that_waits_for_the_last_product(self):
        for value, found in ((4, []), (3, [75])):  # the last of the four products raises it to 4
            self.assertEqual(self.others((75, "COPY", f"S[5] (Tensor)>={value} dst=fp32@0x8000[1,8][4,2]")), found)

    def test_the_place_of_a_tile_is_given_away_piece_by_piece(self):
        # Behind the last load both products read 0x8000, and only the first one 0x8040 as well.
        for at, found in (("0x8040", []), ("0x8000", [75])):
            self.assertEqual(self.others((75, "COPY", f"S[5] (Tensor)>=3 dst=fp32@{at}[1,8][4,2]"), narrow=True), found)

    def test_where_a_write_lies(self):
        for at, steps, count in (("0x807c", "1,8", 1), ("0x7fd4", "1,8", 1), ("0x8080", "1,8", 0), ("0x7fd0", "1,8", 0),
                                 ("0x80a0", "-1,-8", 1), ("0x7ffc", "-1,-8", 0)):
            self.assertEqual(len(self.others((40, "COPY", f"dst=fp32@{at}[{steps}][4,2]"))), count, (at, steps))
        one = "dst_elem_size=4 dst_pattern=[1,1][1,1] dst_addr_imm={:#x}"
        self.assertEqual(self.others((40, "DMA_DIRECT2D", one.format(TABLE + 0x8040))), [40])
        self.assertEqual(self.others((40, "DMA_DIRECT2D", one.format(0x804200008040))), [])
        # A column by a register, of the tile at 0x4000 and of one at the slots.
        for base, count in ((0x4000, 0), (0x8000, 1)):
            add = (39, "ALU_OP", f"op=ADD dtype=uint32 src0=$R[61] src1={base:#x} dst=$R[60]")
            self.assertEqual(len(self.others(add, (40, "CAST", "dst=bf16@$R[60]@[1,1][8,1]"))), count)

    def test_what_it_cannot_judge_is_told(self):
        self.assertEqual(self.others(clear=False), [None])
        for code, text in (("NEW_OP", "x=1"), ("COPY", "dst=fp4@0x8000[1][8]")):
            with self.assertRaises(SystemExit):
                self.others((40, code, text))
        self.assertEqual(self.others((40, "CAST", "dst=bf16@$R[3]@[1][8]")), [40])


class WholePacket(unittest.TestCase):
    def packet(self):
        def stage(neff, slots, **more):
            return dict(neff=neff, cores=[[dict(tensor=1 if slots else 0)]], **more)

        return dict(tensors=[dict(name="router.s0", shape=[30, 128]), dict(name="expert_places.r8.n32.c0", shape=[1])],
                    programs=[dict(stages=[stage("a", True), stage("b", True)]),
                              dict(stages=[stage("p", False, short=[dict(reach=128, neff="p.short")])])])

    def test_every_form_of_a_stage_counts(self):
        self.assertEqual(sorted(check.compiled(self.packet())), ["a", "b", "p", "p.short"])
        self.assertEqual([check.listed_slots(self.packet(), s) for s in check.compiled(self.packet()).values()],
                         [32, 32, 0, 0])

    def test_a_trace_without_a_layer_fails(self):
        for layers, passed in ((15, True), (14, False)):
            programs = dict(a=dict(layers=15, passed=True), b=dict(layers=layers, passed=True))
            check.layers_missing(self.packet(), programs)
            self.assertEqual([p["passed"] for p in programs.values()], [passed, passed])


class Report(unittest.TestCase):
    @mock.patch.object(check, "libnrt_version", lambda: "2.36.47.0")
    def test_only_the_same_neff_from_the_same_checker_counts_as_passed_before(self):
        import json
        import tempfile
        bound = lambda *names: [[{"tensor": n} for n in names]]
        packet = {"tensors": [{"name": "expert_places.n58.c0"}, {"name": "router.s0", "shape": [30]}]}
        stages = {"a.neff": {"neff": "a.neff", "cores": bound(0, 1)}, "b.neff": {"neff": "b.neff", "cores": bound(1)}}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            kept = lambda: sorted(check.passed_before(folder, packet, stages))
            self.assertEqual(kept(), [])
            (folder / "a.neff").write_bytes(b"a")
            (folder / "b.neff").write_bytes(b"b")
            checker = check.digest(Path(check.__file__))

            def report(**of_a):
                one = lambda neff: dict(passed=True, checker=checker, sha256=check.digest(folder / neff))
                found = {"a.neff": one("a.neff") | {"slots": 58} | of_a, "b.neff": one("b.neff"), "gone.neff": {}}
                (folder / "trace-check.json").write_text(json.dumps({"programs": found}))
            report()
            self.assertEqual(kept(), ["a.neff", "b.neff"])
            report(libnrt="2.36.47.0")
            self.assertEqual(kept(), ["a.neff", "b.neff"])
            for other in (dict(passed=False), dict(checker="older"), dict(slots=46), dict(libnrt="2.31.0.0")):
                report(**other)
                self.assertEqual(kept(), ["b.neff"], other)
            report()
            (folder / "a.neff").write_bytes(b"emitted again")
            self.assertEqual(kept(), ["b.neff"])

    def test_layers_are_counted_once_both_stages_are_there(self):
        stage = lambda neff: {"neff": neff, "cores": [[{"tensor": 0}]]}
        packet = {"tensors": [{"name": "expert_places.n58.c0"}, {"name": "router.s0", "shape": [30]}],
                  "programs": [{"stages": [stage("a.neff"), stage("b.neff")]}]}
        done = {"a.neff": dict(layers=15, passed=True)}
        self.assertEqual(check.layers_missing(packet, done), [])
        self.assertTrue(done["a.neff"]["passed"])
        self.assertEqual(len(check.layers_missing(packet, done | {"b.neff": dict(layers=14, passed=True)})), 1)
        self.assertFalse(done["a.neff"]["passed"])


if __name__ == "__main__":
    unittest.main()
