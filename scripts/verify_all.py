#!/usr/bin/env python3
"""Recompute the finite certificates for the five-rung ladder.

All inequalities use integers or fractions. A separate dense symmetric
eigensolver checks the low-dimensional spectra in floating point.
"""
import ctypes
import ctypes.util
import json
import os
from array import array
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, prod, sqrt
from pathlib import Path
from random import Random

os.environ["OMP_NUM_THREADS"] = "1"
if not __debug__:
    raise RuntimeError("Run without -O so that certificate assertions are enabled.")

popcount = getattr(int, "bit_count", lambda n: bin(n).count("1"))
EDGES = tuple((i, (i + s) % 5) for i in range(5) for s in (-1, 0, 1))
FIRST, SECOND = (1 << EDGES.index(e) for e in ((0, 4), (4, 0)))
FULL = (1 << 15) - 1
CUTS = (FULL, FULL ^ FIRST, FULL ^ FIRST ^ SECOND)


def difference_rows(rows):
    """Successive forward differences at the first node, for vector data."""
    out = []
    while rows:
        out.append(rows[0])
        rows = [[b - a for a, b in zip(left, right)]
                for left, right in zip(rows, rows[1:])]
    return out


def dot(v, w):
    return sum(a * b for a, b in zip(v, w))


def multiply(a, b):
    cols = list(zip(*b))
    return [[dot(row, col) for col in cols] for row in a]


def signed_digits(n, width, length):
    """Balanced radix expansion. Callers bound all coefficient magnitudes."""
    base = 1 << width
    out = []
    for _ in range(length):
        digit = (n + base // 2) % base - base // 2
        out.append(digit)
        n = (n - digit) >> width
    assert n == 0
    return out


def multiplicities(L):
    p, m = 8 * (2*L-1) * (L-1), (2*L-1) * (4*L-1)
    assert p % 3 == m % 3 == 0
    return p // 3, m // 3


def dense_eigenvalues(matrix):
    """Use the system LAPACK if available, otherwise use the dense Krylov space.

    All flag indices are in one orbit. Every distinct eigenvalue therefore
    has positive spectral weight at the first index. Lanczos reduces a dense
    multiplication to at most five coordinates; Jacobi diagonalization gives
    the eigenvalues and the first components give their multiplicities.
    """
    name = ctypes.util.find_library("lapack") or ctypes.util.find_library("Accelerate")
    try:
        lib = ctypes.CDLL(name) if name else None
    except OSError:
        lib = None
    if lib is not None:
        solve = getattr(lib, "dsyev_", None)
        if solve is not None:
            n = ctypes.c_int(len(matrix))
            data = array("d", (x for row in matrix for x in row))
            buf = (ctypes.c_double * len(data)).from_buffer(data)
            eig = (ctypes.c_double * n.value)()
            lwork = ctypes.c_int(max(1, 64*n.value))
            work = (ctypes.c_double * lwork.value)()
            info = ctypes.c_int()
            ref = ctypes.byref
            solve(b"N", b"U", ref(n), buf, ref(n), eig, work, ref(lwork), ref(info))
            assert info.value == 0
            return list(eig)
    n = len(matrix)
    basis = [[1.0] + [0.0] * (n-1)]
    diagonal, off = [], []
    while True:
        q = basis[-1]
        v = [dot(row, q) for row in matrix]
        diagonal.append(dot(v, q))
        for u in basis:
            proj = dot(v, u)
            v = [a - proj*b for a, b in zip(v, u)]
        length = sqrt(dot(v, v))
        if length < 1e-9:
            break
        assert len(basis) < n
        off.append(length)
        basis.append([x/length for x in v])
    m = len(basis)
    a = [[0.0]*m for _ in basis]
    vectors = [[float(i == j) for j in range(m)] for i in range(m)]
    for i, value in enumerate(diagonal):
        a[i][i] = value
    for i, value in enumerate(off):
        a[i][i+1] = a[i+1][i] = value
    for _ in range(100*m*m):
        i, j = max(combinations(range(m), 2), key=lambda ij: abs(a[ij[0]][ij[1]]))
        if abs(a[i][j]) < 1e-13:
            break
        theta = (a[j][j]-a[i][i])/(2*a[i][j])
        t = (1 if theta >= 0 else -1)/(abs(theta)+sqrt(1+theta*theta))
        c = 1/sqrt(1+t*t)
        s = c*t
        a[i][i], a[j][j] = a[i][i]-t*a[i][j], a[j][j]+t*a[i][j]
        a[i][j] = a[j][i] = 0
        for k in range(m):
            if k != i and k != j:
                x, y = a[k][i], a[k][j]
                a[k][i] = a[i][k] = c*x-s*y
                a[k][j] = a[j][k] = s*x+c*y
            x, y = vectors[k][i], vectors[k][j]
            vectors[k][i], vectors[k][j] = c*x-s*y, s*x+c*y
    return sorted(a[i][i] for i in range(m) for _ in range(round(n*vectors[0][i]**2)))


def spectral():
    targets = {}
    for d in (3, 4, 5, 6, 8):
        L, n = 2**(d-2), 2**d-1
        rows = [sum(1 << y for y in range(1, n+1) if popcount(x & y) % 2)
                for x in range(n+1)]
        states = [(x, y) for x in range(1, n+1) for y in range(1, n+1)
                  if rows[x] >> y & 1]
        p, m = multiplicities(L)
        assert 1 + 2*(n-1) + p + m == len(states) == 2*L*n
        assert L*(2*L+1) + 2*L*(n-1) + Q(L*p,2) - L*m == 2*L*n
        assert all(popcount(rows[x] & rows[y]) == L*(1+(x==y))
                   for x in range(1,n+1) for y in range(1,n+1))
        # The permitted intermediate rows depend only on the target column.
        middle = [[rows[z] for z in range(1, n+1) if z & 1 and rows[v] >> z & 1]
                  for v in range(n+1)]
        # Repeated column intersections are counted once. The identity below
        # is still compared independently at every target flag.
        cache = {}
        for u, v in states:
            right = rows[1] & rows[u]
            count = 0
            for row in middle[v]:
                key = right & row
                if key not in cache:
                    cache[key] = popcount(key)
                count += cache[key]
            a, b = v & 1, u & 1
            assert 2*count == L*L*(1+(1 == u))*(1+(1 == v))-L*(1-2*a-2*b+a*b)
        targets[d] = len(states)
        if d <= 5:
            mat = [[int(bool((rows[x] >> v & 1) and (rows[u] >> y & 1)))
                    for u, v in states] for x, y in states]
            counts = [1, n-1, n-1, p, m]
            expected = [L*(2*L+1), L*(1+sqrt(L)), L*(1-sqrt(L)), L/2, -L]
            want = sorted(val for val, mult in zip(expected, counts) for _ in range(mult))
            actual = dense_eigenvalues(mat)
            assert len(actual) == len(want) and max(abs(a-b) for a,b in zip(actual,want)) < 1e-8
            # The trace is the number of returns from one flag times the orbit size.
            endpoints = mat[0]
            for _ in range(4):
                endpoints = [dot(row, endpoints) for row in mat]
            surplus = Q(L**5*(2*L-1)*(80*L**2+155*L+17), 4)
            assert endpoints[0]*len(states) == (L*(2*L+1))**5 + surplus
    L = 8
    _, m = multiplicities(L)
    k = 1 + (4*L-2) + m
    deficit = L*(2*(4*L-2)-Q(m,2))
    assert (k, deficit) == (186, -140)
    p, m = multiplicities(64)
    assert Q(17,5)**4 > 129 and Q(7,4)**4 > 9 and Q(8,5)**4 < 7
    assert Q(27,64)**4 > Q(1,32)
    upper = 129*Q(17,5) + 254*(9*Q(7,4)-7*Q(8,5)) + p*Q(27,64)-m
    assert upper == -Q(7983,40)
    # With i,j old zero factors, the exponent is it+j(1-t).
    # Its difference from min(t,1-t) is affine on each closed half interval.
    for i,j in product(range(3),repeat=2):
        if i+j:
            assert all(i*t+j*(1-t)>=min(t,1-t) for t in (0,Q(1,2),1))
    weyl = Q(255**2, 64*2**30)
    assert weyl < Q(1,2**20) and 129+weyl < 130 and 130 < 4**4
    assert 5*255**2*weyl < 1
    # After clearing 32, the fifth-surplus identity has degree at most three.
    for v in (2,4,8,16):
        pos,neg = multiplicities(v)
        odd = 2*sum(comb(5,k)*v**(k//2) for k in (0,2,4))
        assert (4*v-2)*odd+Q(pos,32)-neg == Q((2*v-1)*(80*v*v+155*v+17),4)
    L = 256
    p, m = multiplicities(L)
    def moment(exponent):
        return 1 + ((4*L-2)*(17**exponent-15**exponent)+Q(p,2**exponent)-m)/(2*L+1)**exponent
    z2, z5 = moment(2), moment(5)
    assert z2 == Q(241196,263169) < 1 < z5
    seed = Counter({36:1, 12:14, 2:56, -4:49, 0:105})
    order = sorted(seed.elements(), reverse=True)[1:]
    assert all(sum(order[:k])+sum(order[-k:]) >= 0 for k in range(1, len(order)+1))
    breaks = (0,14,49,70,154,175,210,224)
    assert [0]+[sum(order[:k])+sum(order[-k:]) for k in breaks[1:]] == [0,112,42,84,84,126,56,168]
    square = Counter()
    for x, a in seed.items():
        for y, b in seed.items():
            square[x*y] += a*b
    square[36**2] -= 1
    hinges = [sum(m*max(0,sign*x-24) for x,m in square.items()) for sign in (1,-1)]
    assert hinges == [40320,44688]
    a, b, g = Q(3,10), Q(21,130), Q(70,39)
    # The symmetric two-dimensional block has trace 1+g and determinant -g.
    assert 1/a-b/a == 1+g and -b/a**2 == -g
    cut = a**3*b**2
    slack = sum((-1)**j*comb(17,i)*comb(17-i,j)*max(0,a**i*b**j-cut)
                for i in range(18) for j in range(18-i) if i+j)
    assert slack == -Q(84609,10562500)
    return dict(flag_targets=targets, dense_dimensions=[3,4,5], deficit=int(deficit),
                fractional_upper=str(upper), weyl_norm_upper=str(weyl), Z2=str(z2),
                Z5=str(z5), tensor_square_hinges=hinges, tensor_17_gap=str(slack))


def binary_rank(rows):
    basis = {}
    for x in rows:
        while x:
            head = x.bit_length()
            if head not in basis:
                basis[head] = x
                break
            x ^= basis[head]
    return len(basis)


def subset_data():
    groups = [Counter() for _ in CUTS]
    ranks, metadata = [], []
    rank_two = [Counter(), Counter()]
    for mask in range(FULL+1):
        rows, col_degrees = [0]*5, [0]*5
        for i, (x,y) in enumerate(EDGES):
            if mask >> i & 1:
                rows[x] |= 1 << y
                col_degrees[y] += 1
        deg = list(map(popcount, rows))
        size = sum(deg)
        vertices = 10 - deg.count(0) - col_degrees.count(0)
        r = binary_rank(rows)
        ranks.append(((-1)**size) << (32*r))
        metadata.append((size,vertices))
        if (mask & (FIRST | SECOND)) and 1 not in deg and 1 not in col_degrees:
            rank_two[int(not (mask & FIRST))][size,deg.count(3),col_degrees.count(3)] += 1
    # Subset zeta transform. All absolute coefficients, even after grouping,
    # are at most 3^15, which fits in one signed radix-2^32 digit.
    for i in range(15):
        step = 1 << i
        for start in range(0,len(ranks),2*step):
            for j in range(start,start+step):
                ranks[j+step] += ranks[j]
    for mask, (size, vertices) in enumerate(metadata):
        for graph, allowed in zip(groups, CUTS):
            if mask & ~allowed == 0:
                graph[size,vertices] += ranks[mask]
    return [{key:signed_digits(val,32,6) for key,val in group.items()} for group in groups], rank_two


def binary_weights(groups):
    def evaluate(N, complement):
        p = Q(N,2*(N-1))
        if complement:
            p = 1-p
        out = []
        for missing, group in enumerate(groups):
            n = 15-missing
            co = [Q(0)]*(n+1)
            for (size,vertices), counts in group.items():
                moment = sum(c*N**(vertices-r) for r,c in enumerate(counts) if c)
                co[size] += Q(moment,2**size*(N-1)**vertices)
            if complement:
                co = [sum((-1)**i*comb(n-i,j-i)*co[i] for i in range(j+1)) for j in range(n+1)]
            raw = [sum(co[j-i]*comb(missing,i)*p**i for i in range(missing+1)
                       if 0 <= j-i <= n)*2**15*(N-1)**12 for j in range(16)]
            assert all(x.denominator == 1 for x in raw)
            out.append(list(map(int,raw)))
        return [b-a for hi,lo in zip(out,out[1:]) for b,a in zip(hi,lo)]
    nonzero = []
    for comp in (False, True):
        newton = difference_rows([evaluate(N,comp) for N in range(8,21)])
        assert all(x >= 0 for row in newton for x in row)
        assert all(x >= 0 for N in (2,4) for x in evaluate(N,comp))
        counts = [sum(v>0 for row in newton for v in row[s:s+16]) for s in (0,16)]
        assert counts == [144,110]
        assert [sum(comb(24,i)*row[k] for i,row in enumerate(newton)) for k in range(32)] == evaluate(32,comp)
        for N in (4,8):
            w = [[1+2*((popcount(x&y)%2) ^ int(comp)) for y in range(1,N)] for x in range(1,N)]
            h,m,j = uniform_strip(w)
            ev = evaluate(N,comp)
            values = [sum(c*2**i for i,c in enumerate(ev[t:t+16])) for t in (0,16)]
            assert values == [2**15*(N-1)**12*x for x in (h-m,m-j)]
        nonzero.append(counts)
    N = 256
    raw = sum(c*N**(10-r) for r,c in enumerate(groups[0][15,10]))
    ratio = Q(raw*(N-1)**5,N**15)
    assert ratio == Q(154113166307124836578125,151115727451828646838272)
    L = N//4
    z5 = 1+Q((2*L-1)*(80*L**2+155*L+17),4*(2*L+1)**5)
    assert ratio == z5*Q((4*L-1)*(2*L+1),8*L*L)**5
    assert (ratio*10**8+Q(1,2))//1 == 101983539
    return dict(edge_subsets=FULL+1, newton_positive=nonzero, density_ratio=str(ratio))


def rank_two(data):
    answers = []
    for gap, low in zip(data,(4,6)):
        terms = Counter()
        for (edges,i,j),count in gap.items():
            s = min(i,j)
            assert (edges-s-low)%2 == 0
            terms[(edges-s-low)//2,s,i-s,j-s] += count
        assert all((i,j) in ((0,0),(2,0),(0,2)) for k,s,i,j in terms)
        for k,s,i,j in list(terms):
            assert terms[k,s,i,j] == terms[k,s,j,i]
        extra = {(k,s):c for (k,s,i,j),c in terms.items() if i==2}
        want = ({(2,0):3,(3,0):23,(3,1):22,(3,2):4} if low==4 else
                {(1,0):2,(2,0):11,(2,1):8,(2,2):1})
        assert extra == want
        ordinary = {(k,s):c for (k,s,i,j),c in terms.items() if (i,j)==(0,0)}
        displayed = ([[1],[7,2],[15,36,10],[9,70,116,65,14,1]] if low==4 else
                     [[5],[10,16,3],[1,14,22,9,1]])
        assert ordinary == {(k,s):v for k,row in enumerate(displayed) for s,v in enumerate(row)}
        changed = Counter()
        for (k,s),c in ordinary.items():
            for l in range(s+1):
                changed[k,k+l] += c*comb(s,l)*(-1)**(s-l)
        d = max(k for k,l in changed)
        e = max(l for k,l in changed)
        mins = []
        for i in range(d+1):
            row = [sum(Q(c*comb(i,k)*comb(j,l),comb(d,k)*comb(e,l))
                       for (k,l),c in changed.items() if k<=i and l<=j) for j in range(e+1)]
            mins.append(min(row))
        assert ((d,e),mins) == (((3,8),[1]*4) if low==4 else ((2,6),[5,Q(19,4),Q(9,2)]))
        answers.append(dict(degrees=[d,e], row_minima=list(map(str,mins))))
    return answers


def partitions(length):
    def visit(p):
        if len(p) == length:
            yield p
        else:
            for j in range(max(p)+2):
                yield from visit(p+(j,))
    yield from visit((0,))


@lru_cache(None)
def flags(m):
    triples = list(combinations(range(m),3))
    types = {frozenset(): ()}
    for s in range(3,m+1):
        for line in combinations(range(m),s):
            types[frozenset(combinations(line,3))] = (s,)
    for x,y in combinations(triples,2):
        if len(set(x) & set(y)) == 1:
            types[frozenset([x,y])] = (3,3)
    order = sorted(types,key=lambda f:(-len(f),sorted(f)))
    return [(f, types[f], [j for j,g in enumerate(order[:i]) if f < g])
            for i,f in enumerate(order)]


def falling(x,k):
    return prod(x-i for i in range(k))


def flag_counts(m,k,r,v):
    counts = []
    for _,kind,supersets in flags(m):
        if not kind:
            total = falling(v,m)
        elif len(kind)==1:
            s, = kind
            total = v*r*falling(k-1,s-1)*falling(v-s,m-s)
        else:
            total = v*r*((r-1)*falling(k-1,2)**2 + falling(k-1,4))
        counts.append(total - sum(counts[j] for j in supersets))
    return counts


def row_factor(points,flag,complement):
    out = []
    for degree in range(len(points)+1):
        weights = [0,0,0]
        for slots in combinations(points,degree):
            points_used = tuple(sorted(set(slots)))
            subsets = (tuple(t) for d in range(len(points_used)+1)
                       for t in combinations(points_used,d)) if complement else [points_used]
            for t in subsets:
                if len(t) <= 2 or t in flag:
                    weights[min(2,len(t))] += (-1)**len(t) if complement else 1
        out.append(tuple(weights))
    return tuple(out)


def design_patterns(complement):
    # Store differences before evaluation so equal row products cancel.
    families = defaultdict(Counter)
    for part in partitions(5):
        m = max(part)+1
        for idx,(flag,_,_) in enumerate(flags(m)):
            for graph,mask in enumerate(CUTS):
                rows = [[part[y] for i,(x,y) in enumerate(EDGES) if x==a and mask>>i & 1]
                        for a in range(5)]
                rows += [[0]]*graph + [[]]*(2-graph)
                pattern = tuple(sorted(row_factor(row,flag,complement) for row in rows))
                for gap,sign in ((graph,1),(graph-1,-1)):
                    if gap in (0,1):
                        families[pattern][m,idx,gap] += sign
    return {pat:[(m,idx,g,c) for (m,idx,g),c in coeff.items() if c]
            for pat,coeff in families.items() if any(coeff.values())}


def design_grid(complement):
    families = design_patterns(complement)
    # Polynomial convolution is multiplication in a sufficiently large radix.
    # The absolute l1 bound below certifies signed digit extraction at each node.
    width = 288
    factors = sorted({factor for pat in families for factor in pat})
    index = {factor:i for i,factor in enumerate(factors)}
    patterns = [(tuple(index[f] for f in pat), terms) for pat,terms in families.items()]
    def evaluate(k,r):
        v = 1+r*(k-1)
        counts = {m:flag_counts(m,k,r,v) for m in range(1,6)}
        packed, bounds = [], []
        for factor in factors:
            co = [a*v*r+b*k*r+c*k for a,b,c in factor]
            packed.append(sum(c << (width*j) for j,c in enumerate(co)))
            bounds.append(sum(map(abs,co)))
        results, errors = [0,0], [0,0]
        for pattern, terms in patterns:
            mass = [0,0]
            for m,idx,g,c in terms:
                mass[g] += c*counts[m][idx]
            if any(mass):
                poly = prod(packed[i] for i in pattern)
                bound = prod(bounds[i] for i in pattern)
                for g in (0,1):
                    results[g] += mass[g]*poly
                    errors[g] += abs(mass[g])*bound
        assert max(errors) < 1 << (width-1)
        return [v for x in results for v in signed_digits(x,width,16)]
    # Take differences in the two parameters separately.
    inner = [difference_rows([evaluate(2+u,2+u+s) for s in range(20)]) for u in range(32)]
    counts = [0,0]
    for s in range(20):
        table = difference_rows([row[s] for row in inner])
        for row in table:
            assert min(row)>=0
            for g in (0,1):
                counts[g] += sum(x>0 for x in row[16*g:16*g+16])
    # Evaluate the symbolic gaps against independent weighted incidence hosts:
    # the lines of the affine plane of order two and the cyclic Fano lines.
    examples = [(4,2,3,list(combinations(range(4),2))),
                (7,3,3,[((i+0)%7,(i+1)%7,(i+3)%7) for i in range(7)])]
    for v,k,r,blocks in examples:
        w = [[1+2*((x in block) ^ complement) for x in range(v)] for block in blocks]
        h,m,j = uniform_strip(w)
        ev = evaluate(k,r)
        values = [sum(c*2**i for i,c in enumerate(ev[t:t+16])) for t in (0,16)]
        assert values == [v**5*(v*r)**7*x for x in (h-m,m-j)]
    assert counts == ([4080,2700] if complement else [2726,2015])
    return counts


def sources():
    result = [[e for i,e in enumerate(EDGES) if mask >> i & 1] for mask in CUTS]
    result.append([(i,(i+d)%7) for i in range(7) for d in (0,1,3)])
    # Generalized Petersen graph G(8,3), with its standard bipartition.
    part = [i for i in range(16) if (i%2)==(i//8)]
    other = sorted(set(range(16))-set(part))
    petersen = [(i,(i+1)%8) for i in range(8)] + [(i,i+8) for i in range(8)]
    petersen += [(8+i,8+(i+3)%8) for i in range(8)]
    result.append([(part.index(x),other.index(y)) if x in part else
                   (part.index(y),other.index(x)) for x,y in petersen])
    return result


def add_trits(a,b,c,d):
    """Two bit planes store the 1 and 2 entries of a ternary vector."""
    empty_left, empty_right = ~(a|b), ~(c|d)
    return ((a & empty_right) | (c & empty_left) | (b & d),
            (b & empty_right) | (d & empty_left) | (a & c))


def ternary_rank(one,two,n):
    mask = (1 << n)-1
    basis = {}
    while one or two:
        a,b = one & mask,two & mask
        one,two = one >> n,two >> n
        while a or b:
            lead = 1 << ((a|b).bit_length()-1)
            if lead not in basis:
                basis[lead] = (a,b) if a & lead else (b,a)
                break
            c,d = basis[lead]
            if a & lead:
                c,d = d,c
            a,b = add_trits(a,b,c,d)
    return len(basis)


def flow_histogram(edges):
    n = 1 + max(y for x,y in edges)
    # Each non-tree edge closes a fundamental cycle with alternating signs.
    tree = defaultdict(list)
    cycles = []
    for x,y in edges:
        left,right = (0,x),(1,y)
        bit = 1 << (n*x+y)
        parent = {left:None}
        queue = [left]
        for u in queue:
            for v,edge in tree[u]:
                if v not in parent:
                    parent[v] = (u,edge)
                    queue.append(v)
        if right not in parent:
            tree[left].append((right,bit))
            tree[right].append((left,bit))
        else:
            one,two = bit,0
            vertex = right
            negative = True
            while vertex != left:
                vertex,e = parent[vertex]
                if negative:
                    two |= e
                else:
                    one |= e
                negative = not negative
            cycles.append((one,two))
    states = [(0,0)]
    for a,b in cycles:
        states = (states + [add_trits(x,y,a,b) for x,y in states]
                  + [add_trits(x,y,b,a) for x,y in states])
    hist = Counter((ternary_rank(x,y,n),popcount(x),popcount(y)) for x,y in states)
    assert len(states)==3**(len(edges)-len(tree)+1)
    return hist


def flow_polynomial(hist, degree):
    # Index by flow rank and by the powers of a,c; homogeneity fixes b.
    polynomial = Counter()
    for (r,n1,n2),mult in hist.items():
        n0 = degree-n1-n2
        real = Counter()
        for i in range(n1+1):
            for j in range(n2+1):
                phase = 2 if (i-j)%3 == 0 else -1
                real[i+j] += phase*comb(n1,i)*comb(n2,j)*(-1)**(n1+n2-i-j)
        for a in range(n0+1):
            for c in range(n0-a+1):
                factor = mult*comb(n0,a)*comb(n0-a,c)*3**a*2**(n0-a-c)
                for s,v in real.items():
                    polynomial[r,a,c+s] += factor*v
    return polynomial


def fourier():
    positive, ranks, sizes = [],[],[]
    polys = []
    for idx,edges in enumerate(sources()):
        degree = max(15,len(edges))
        hist = flow_histogram(edges)
        sizes.append(sum(hist.values()))
        d = max(r for r,n1,n2 in hist)
        ranks.append(d)
        polys.append(flow_polynomial(hist,degree))
        # Independent row integration on f(0),f(1),f(2) = 1,3,6, at D=0.
        simple = [[(1,3,6)[(i+j)%3] for j in range(3)] for i in range(3)]
        expected = integer_density(edges,simple)*Q(10,3)**(degree-len(edges))
        value = sum(c*2**(degree-a-b)*3**b for (r,a,b),c in polys[-1].items())
        assert Q(value,2*3**degree)==expected
        if idx<3:
            labels = list(product(range(3),repeat=2))
            w = [[(1,3,6)[(u+v+x*y)%3] for v,y in labels] for u,x in labels]
            value = sum(Q(c*2**(degree-a-b)*3**b,3**r) for (r,a,b),c in polys[-1].items())
            assert value/(2*3**degree)==uniform_strip(w)[idx]
        if idx == 0:
            continue
        if idx in (1,2):
            high,low = polys[idx-1],polys[idx]
            d = ranks[idx-1]
        else:
            high,low = polys[idx],flow_polynomial({(0,0,0):1},degree)
        count = 0
        for a,c in {(a,c) for r,a,c in high.keys() | low.keys()}:
            for j in range(d+1):
                value = sum(Q((high[i,a,c]-low[i,a,c])*comb(j,i),comb(d,i))
                            for i in range(j+1))
                assert value>=0
                count += value>0
        positive.append(count)
    assert sizes == [729,243,81,6561,19683]
    assert [ranks[i] for i in (0,1,3,4)] == [4,4,6,7]
    assert positive == [504,345,1160,1824]
    return dict(flows=sizes, ranks=ranks, bernstein_positive=positive)


def canonical_core(a,b,edges):
    def encode(n, pairs):
        rows = [[y for u,y in pairs if u==x] for x in range(1+max(u for u,y in pairs))]
        return min(tuple(sorted(sum(1 << order[y] for y in row) for row in rows))
                   for order in permutations(range(n)))
    key = encode(b,edges)
    if a==b:
        key = min(key,encode(a,[(y,x) for x,y in edges]))
    return a,b,key


def integer_density(edges,w,scale=1):
    """Direct uniform density, integrating rows conditional on all columns."""
    xs = sorted({x for x,y in edges})
    ys = sorted({y for x,y in edges})
    m,n = len(w),len(w[0])
    groups = [tuple(ys.index(y) for u,y in edges if u==x) for x in xs]
    @lru_cache(None)
    def row_sum(labels):
        return sum(prod(row[j] for j in labels) for row in w)
    total = sum(prod(row_sum(tuple(labels[j] for j in group)) for group in groups)
                for labels in product(range(n),repeat=len(ys)))
    return Q(total,m**len(xs)*n**len(ys)*scale**len(edges))


def named_cores():
    def theta(lengths):
        edges = []
        fresh = 2
        for length in lengths:
            path = [0]+list(range(fresh,fresh+length-1))+[1]
            fresh += length-1
            edges.extend(zip(path,path[1:]))
        return edges
    def cycle(vertices):
        return list(zip(vertices,vertices[1:]+vertices[:1]))
    def bipartite_key(edges):
        adj = defaultdict(set)
        for x,y in edges:
            adj[x].add(y)
            adj[y].add(x)
        color = {}
        for root in adj:
            if root in color:
                continue
            color[root] = 0
            queue = [root]
            for x in queue:
                for y in adj[x]:
                    if y not in color:
                        color[y] = 1-color[x]
                        queue.append(y)
                    assert color[x]!=color[y]
        sides = sorted(([v for v in adj if color[v]==s] for s in (0,1)),key=len)
        a,b = sides
        return canonical_core(len(a),len(b),[(i,j) for i,x in enumerate(a) for j,y in enumerate(b) if y in adj[x]])
    graphs = [cycle(list(range(l))) for l in (4,6,8)]
    graphs.extend([cycle([0,1,2,3])+cycle([4,5,6,7]),cycle([0,1,2,3])+cycle([0,4,5,6])])
    graphs.extend(theta(l) for l in [(2,2,2),(2,2,4),(1,3,3)])
    graphs += [list(product(range(2),range(2,6))),
               [(i,j) for i in range(3) for j in range(3,6) if (i,j)!=(0,3)]]
    return {bipartite_key(edges) for edges in graphs}


def census():
    cores = {}
    for b in range(2,5):
        for a in range(2,b+1):
            pairs = list(product(range(a),range(b)))
            for size in range(2*b,min(a*b,8)+1):
                for edges in combinations(pairs,size):
                    dr,dc = Counter(x for x,y in edges),Counter(y for x,y in edges)
                    if len(dr)==a and len(dc)==b and min(min(dr.values()),min(dc.values()))>=2:
                        cores.setdefault(canonical_core(a,b,edges),edges)
    assert sorted(map(len,cores.values())) == [4,6,6,7,8,8,8,8,8,8]
    assert set(cores)==named_cores()
    hosts = [([[0,9,6],[9,0,6],[6,6,3]],5),
             ([[0,4,12,4],[12,4,4,0],[0,12,0,8],[8,0,4,8]],5),
             ([[1,0,1,2,1,1],[0,2,1,1,2,0],[2,1,1,0,0,2]],1)]
    marked = 0
    for host,scale in hosts:
        for w in (host,list(zip(*host))):
            assert all(sum(row)==scale*len(w[0]) for row in w)
            for edges in cores.values():
                value = integer_density(edges,w,scale)
                for e in edges:
                    assert value >= integer_density([f for f in edges if f!=e],w,scale)
                    marked += 1
    assert len(cores)==10 and marked==426
    w,scale = hosts[0]
    r = [sum(Q(dot(row,other),3*scale**2)**2 for other in w)/3 for row in w]
    assert r == [Q(747,625),Q(747,625),Q(627,625)]
    nine = sum(r[i]*(Q(w[i][j],scale)-1)*r[j] for i,j in product(range(3),repeat=2))/9
    assert nine == -Q(128,78125)
    mu,nu = [Q(1,10),Q(9,10)],[Q(1,2)]*2
    w = [[2,0],[0,1]]
    row = [dot(x,nu) for x in w]
    col = [dot(y,mu) for y in zip(*w)]
    rooted = [sum(w[i][j]*col[j]*nu[j] for j in range(2)) for i in range(2)]
    four = sum(mu[i]*row[i]**2*rooted[i] for i in range(2))-dot(mu,[v*v for v in row])*dot(mu,rooted)
    assert four == -Q(27,1600)
    return dict(cores=len(cores),marked_comparisons=marked,ninth_edge=str(nine),four_edge_split=str(four))


def rung_data(w,mu,nu):
    flags = [(i,j) for i,row in enumerate(w) for j,v in enumerate(row) if v]
    masses = [mu[x]*nu[y]*w[x][y] for x,y in flags]
    cross = [[w[x][v] for u,v in flags] for x,y in flags]
    kernel = [[cross[i][j]*cross[j][i] for j in range(len(flags))] for i in range(len(flags))]
    transfer = [[k*m for k,m in zip(row,masses)] for row in kernel]
    return flags,masses,cross,kernel,transfer


def uniform_strip(w):
    # Keep the denominator outside the dense integer products.
    n,m = len(w),len(w[0])
    volume = n*m
    mean = Q(sum(map(sum,w)),volume)
    assert all(Q(sum(row),m)==mean for row in w) and all(Q(sum(col),n)==mean for col in zip(*w))
    _,weights,D,K,T = rung_data(w,[1]*n,[1]*m)
    two = multiply(T,T)
    paths = multiply(two,two)
    closes = (K,D,[[1]*len(weights)]*len(weights))
    return [Q(sum(weights[i]*dot(row,close[i]) for i,row in enumerate(paths)),volume**5)*mean**g
            for g,close in enumerate(closes)]


def strip_and_pins():
    eta = Q(1,100)
    z = eta-eta**2/4
    a,b,c = 1+2*z/3,2-4*z/9,4-eta**2/2
    w = [[Q(1,2),a,2-z,0],[a,b,0,0],[2-z,0,eta,c],[0,0,c,eta**2]]
    mu = [Q(i,8) for i in (2,3,2,1)]
    assert all(dot(row,mu)==1 for row in w)
    flags,pi,cross,kernel,transfer = rung_data(w,mu,mu)
    two = multiply(transfer,transfer)
    arms = two[flags.index((3,3))]
    law = [x/sum(arms) for x in arms]
    rh,rm = (sum(p*dot(row,law) for p,row in zip(law,matrix)) for matrix in (kernel,cross))
    assert Q(6565,10000)<rh<Q(6566,10000) and Q(8092,10000)<rm<Q(8093,10000)
    paths = multiply(two,two)
    h,m,j = [sum(pi[i]*v*close[i][s] for i,row in enumerate(paths) for s,v in enumerate(row))
             for close in (kernel,cross,[[1]*len(pi)]*len(pi))]
    assert h>m>j>1
    # Rectangular, non-biregular hosts with structural zeros: compare direct
    # column exposure with the tilted transfer and the column-degree bound.
    left,right = [Q(1,3),Q(2,3)],[Q(1,6),Q(2,6),Q(3,6)]
    examples = 0
    for bits in range(1,64):
        w = [[(bits >> (3*i+j)) & 1 for j in range(3)] for i in range(2)]
        s = [dot(left,col) for col in zip(*w)]
        Z = dot(right,[v**3 for v in s])
        mean = dot(right,s)
        B = sum(right[a]*right[b]*s[a]*s[b]*sum(left[i]*w[i][a]*w[i][b]
                for i in range(2))**2 for a,b in product(range(3),repeat=2))
        norm = [[Q(value)/s[col] if s[col] else 0 for col,value in enumerate(row)] for row in w]
        tilted = [r*x**3/Z for r,x in zip(right,s)]
        _,pi,D,K,T = rung_data(norm,left,tilted)
        two = multiply(T,T)
        paths = multiply(two,two)
        calculated = [Z**5*sum(pi[i]*p*close[i][k] for i,row in enumerate(paths)
                                for k,p in enumerate(row)) for close in (K,D,[[1]*len(pi)]*len(pi))]
        # Integer atom masses avoid fraction overhead in direct five-column exposure.
        raw = [0,0,0]
        for labels in product(range(3),repeat=5):
            colmass = prod([1,2,3][v] for v in labels)
            for g,mask in enumerate(CUTS):
                groups = [[labels[y] for e,(i,y) in enumerate(EDGES) if x==i and mask>>e&1]
                          for x in range(5)]
                if g>=1:
                    groups.append([labels[4]])
                if g==2:
                    groups.append([labels[0]])
                value = colmass*prod(sum((i+1)*prod(w[i][y] for y in group)
                                         for i in range(2)) for group in groups)
                raw[g] += value*3**(2-g)
        assert calculated == [Q(x,3**7*6**5) for x in raw]
        assert calculated[2] >= B**4/Z**3 >= Z**5 >= mean**15
        examples += 1
    return dict(pinned_h_over_j=str(rh),pinned_m_over_j=str(rm),rectangular_hosts=examples)


def moments_and_girth():
    exceptional = []
    for d in range(2,8):
        for e in range(2,d+1):
            p = min(Q(d,1+e*(d-1)),Q(e,1+d*(e-1)))
            if Q(d**4+e**4-1,(d+e-1)**4) < p/(2-p):
                exceptional.append((d,e))
    assert exceptional==[(2,2),(3,3)]
    steps = Counter(sum(x) for x in product((-1,0,1),repeat=4))
    assert (steps[0],steps[1],steps[-1])==(19,16,16)
    assert Q(51,81)>Q(1,2) and Q(2*3**4-1+2*2*2*3,625)>Q(3,11)
    # Enumerate surviving terms of the one-sided third-moment expansion.
    w = [[3,2,1],[2,4,0],[1,2,3],[2,0,4]]
    v = [[x-2 for x in row] for row in w]
    assert all(sum(row)==0 for row in v) and all(sum(col)==0 for col in zip(*v))
    gram = [[sum(row[i]*row[j] for row in v) for j in range(3)] for i in range(3)]
    assert all(sum(prod(row[j] for j in js) for row in v)==0 for js in product(range(3),repeat=3))
    totals = [Q(0)]*3
    for choices in product(range(4),repeat=5):
        active = []
        for i,c in enumerate(choices):
            if c:
                row = [y for x,y in EDGES if x==i]
                row.pop(c-1)
                active.append((i,*row))
        if 1 in Counter(y for _,a,b in active for y in (a,b)).values():
            continue
        val = Q(sum(prod(gram[labels[a]][labels[b]] for _,a,b in active)
                    for labels in product(range(3),repeat=5)),3**5*16**len(active))
        assert val>=0
        bits = sum(1 << EDGES.index((x,y)) for x,a,b in active for y in (a,b))
        for i,cut in enumerate(CUTS):
            if bits & ~cut == 0:
                totals[i] += val
    assert totals == [integer_density(g,w,2) for g in sources()[:3]]
    return dict(degree_pairs=21,exceptional=exceptional,third_moment_expansions=3)


def entropy():
    weights = [Q(1,16),Q(15,16)]
    diagonal = [[1/weights[0],0],[0,1/weights[1]]]
    _,pi,cross,kernel,T = rung_data(diagonal,weights,weights)
    two = multiply(T,T)
    paths = multiply(two,two)
    assert sum(pi[i]*sum(row) for i,row in enumerate(paths))==sum(w**-3 for w in weights)
    closed = [[pi[i]*v*kernel[i][j] for j,v in enumerate(row)] for i,row in enumerate(paths)]
    assert [closed[i][i] for i in range(2)]==[w**-5 for w in weights]
    assert sum(pi[i]*dot(row,pi) for i,row in enumerate(kernel))==2
    q = 11
    def shortfall(k):
        return Q(sum(k-min(3,len(set(x))) for x in product(range(q),repeat=k)),q**k)
    gap = 5*shortfall(3)-shortfall(5)
    assert gap==-Q(10074,14641)
    bell = [1]
    for n in range(12):
        bell.append(sum(comb(n,j)*bell[j] for j in range(n+1)))
    k = 10**8
    assert bell[-1]==4213597
    for n in range(4):
        majorant = n-Q(falling(n,2),4)+Q(falling(n,3),8)
        assert majorant>=0 and majorant**2 >= n
    delta = Q(bell[-1],k) + Q(396,k*k)
    bound = Q(7,8)+Q(11,8)*delta
    assert bound==Q(18658739175001089,20000000000000000)<Q(933,1000)
    residuals = []
    for n,marks in ((5,(1,1,0,0,0)),(3,(1,1,1,1,1))):
        w = [[int((i-j)%n in (1,n-1)) for j in range(n)] for i in range(n)]
        # The common denominator for T3 and Q*Q is 16 on these cycle hosts.
        factors = {}
        for a,b,c in product(range(n),repeat=3):
            triple = 2*n*n*sum(x*y*z for x,y,z in zip(w[a],w[b],w[c]))
            base = n*n*dot(w[a],w[b])*dot(w[a],w[c])
            factors[a,b,c] = (base,triple-base)
        value = Q(sum(prod(factors[x[i],x[i-1],x[(i+1)%5]][mark] for i,mark in enumerate(marks))
                      for x in product(range(n),repeat=5)),(16*n)**5)
        residuals.append(value)
    assert residuals==[-Q(109375,524288),-Q(3645,524288)]
    return dict(common_column_gap=str(gap),symmetrized_upper=str(bound),cyclic_terms=list(map(str,residuals)))


def peel(triples):
    faces = list(triples)
    while True:
        counts = Counter(p for f in faces for p in combinations(f,2))
        kept = [f for f in faces if all(counts[p]>1 for p in combinations(f,2))]
        if len(kept)==len(faces):
            break
        faces = kept
    remaining = set(range(len(kept)))
    while remaining:
        component = [remaining.pop()]
        for i in component:
            adj = [j for j in remaining if set(kept[i]) & set(kept[j])]
            component.extend(adj)
            remaining.difference_update(adj)
        family = [kept[i] for i in component]
        if len(set(family))==1:
            assert len(family) in (2,3)
        else:
            points = sorted(set().union(*family))
            assert len(points)==4 and sorted(family)==list(combinations(points,3))
    return len(kept)


def pair_systems():
    original = [(0,1,3),(0,1,9),(0,2,3),(0,2,9),(1,3,10),(1,7,10),(1,7,12),
                (1,9,12),(2,3,4),(2,4,9),(3,4,11),(3,10,11),(4,8,9),(4,8,11),
                (5,6,7),(5,6,11),(5,7,10),(5,10,11),(6,7,12),(6,8,11),(6,8,12),(8,9,12)]
    pair_counts = Counter(e for face in original for e in combinations(face,2))
    assert len(set().union(*original))+len(original)==35 and 3*len(original)==66
    assert len(pair_counts)==33 and set(pair_counts.values())=={2}
    graphs = sources()
    missing = set(product(range(5),repeat=2))-set(graphs[0])
    assert len(missing)==10
    # A connected two-regular graph on the ten bipartition vertices is C10.
    adj = defaultdict(set)
    for x,y in missing:
        adj[x].add(y+5)
        adj[y+5].add(x)
    seen = {0}
    queue = [0]
    for u in queue:
        for v in adj[u]-seen:
            seen.add(v)
            queue.append(v)
    assert len(seen)==10 and all(len(nbr)==2 for nbr in adj.values())
    for idx in (0,3,4):
        edges = graphs[idx]
        for oriented in (edges,[(y,x) for x,y in edges]):
            triples = defaultdict(list)
            for x,y in oriented:
                triples[y].append(x)
            faces = [tuple(sorted(f)) for f in triples.values()]
            counts = Counter(e for f in faces for e in combinations(f,2))
            if idx==0:
                assert all(counts[tuple(sorted(((i-1)%5,(i+1)%5)))]==1 for i in range(5))
            else:
                assert set(counts.values())=={1}
            assert peel(faces)==0
    assert peel(list(combinations(range(4),3)))==4
    assert peel([(0,1,2),(0,1,2),(0,3,4)])==2
    exhaustive,sampled = 0,0
    for n in range(3,8):
        triples = list(combinations(range(n),3))
        def visit(start,faces,degrees):
            nonlocal exhaustive
            peel(faces)
            exhaustive += 1
            for i in range(start,len(triples)):
                f = triples[i]
                if all(degrees[x]<3 for x in f):
                    for x in f:
                        degrees[x] += 1
                    visit(i,faces+[f],degrees)
                    for x in f:
                        degrees[x] -= 1
        if n<=5:
            visit(0,[],[0]*n)
        else:
            rng = Random(370+n)
            for _ in range(1800):
                faces,degrees = [],Counter()
                for j in range(2*n):
                    f = triples[rng.randrange(len(triples))]
                    if all(degrees[x]<3 for x in f):
                        faces.append(f)
                        degrees.update(f)
                peel(faces)
                sampled += 1
    assert (exhaustive,sampled)==(573,3600)
    return dict(named_orientations=6,exhaustive=exhaustive,sampled=sampled,total=exhaustive+sampled)


def sign_cycle():
    weights = [[2,4,1],[3,1,3],[1,1,5],[2,2,3]]
    means = [Q(c-a,7) for a,b,c in weights]
    states = list(product(range(2),range(2),(-1,0,1)))
    pi = [Q(weights[2*a+b][z+1],28) for a,b,z in states]
    def entry(s,t):
        a,b,z = s
        c,d,y = t
        return z*y*means[2*a+d]*means[2*c+b]
    B = [[entry(s,t)*p for t,p in zip(states,pi)] for s in states]
    full = [[x+p for x,p in zip(row,pi)] for row in B]
    def trace_fifth(mat):
        two = multiply(mat,mat)
        four = multiply(two,two)
        return sum(dot(row,col) for row,col in zip(four,zip(*mat)))
    q = [[sum(means[2*i+a]*means[2*j+a] for a in range(2))/4 for j in range(2)] for i in range(2)]
    tau = sum(v*v for row in q for v in row)
    v = [1]*len(pi)
    path = []
    for k in range(4):
        v = [dot(row,v) for row in B]
        path.append(dot(pi,v))
    a,b,c,d = path
    assert a==tau and c>=-b and min(b,d)>=0
    cyclic = trace_fifth(B)
    value = trace_fifth(full)
    assert abs(cyclic)<=tau**2 and value >= 1+5*tau+4*tau**2
    profiles = Counter()
    for mask in range(32):
        if mask==31:
            profiles['cycle'] += 1
        else:
            cut = next(i for i in range(5) if not mask>>i&1)
            lengths = []
            length = 0
            for step in range(1,6):
                if mask >> ((cut+step)%5) & 1:
                    length += 1
                elif length:
                    lengths.append(length)
                    length = 0
            profiles[tuple(sorted(lengths))] += 1
    assert profiles == {():1,(1,):5,(1,1):5,(2,):5,(1,2):5,(3,):5,(4,):5,'cycle':1}
    assert value == 1+5*a+5*a*a+5*b+5*a*b+5*c+5*d+cyclic
    return dict(subsets=32,tau=str(tau),density=str(value))


def shift_moments():
    # Check the determinant-sign averaging identity independently by summing
    # over shifts, including collisions. The general proof uses orthogonality.
    cases = 0
    for q in (3,5,7):
        squares = {(a*a)%q for a in range(1,q)}
        chi = [0]+[1 if a in squares else -1 for a in range(1,q)]
        for s in range(1,5):
            total = sum(sum(prod(chi[(x-u)%q] for u in shifts) for x in range(q))**2
                        for shifts in product(range(q),repeat=s))
            expected = Q(1,q)*Q(q-1,q)**s + Q(q-1,q)*Q(-1,q)**s
            assert Q(total,q**(s+2))==expected
            cases += 1
    return cases


def main():
    groups,rank_counts = subset_data()
    result = {
        "spectral":spectral(), "binary_weights":binary_weights(groups),
        "steiner_newton_positive":[design_grid(False),design_grid(True)],
        "fourier":fourier(), "rank_two":rank_two(rank_counts),
        "edge_deletion":census(), "strip":strip_and_pins(),
        "other_biregular_classes":moments_and_girth(), "entropy":entropy(),
        "pair_peeling":pair_systems(), "one_coordinate":sign_cycle(),
        "quadratic_character_shift_checks":shift_moments(),
    }
    path = Path(__file__).resolve().parent.parent / "verification_summary.json"
    path.write_bytes((json.dumps(result,indent=2,sort_keys=True)+"\n").encode("ascii"))
    print("Finite certificates passed. Wrote verification_summary.json.")


if __name__ == "__main__":
    main()
