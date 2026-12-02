# E_⊥ 各向異性探針：驗證二十面體 5-design 對 K4 立方諧波的保護
import math
print('=== 為什麼 E8/H3 的 c4 應該 ≈ 0：二十面體是 5-design ===')
print()
phi = (1+math.sqrt(5))/2
# 12 個二十面體頂點：(0,±1,±φ), (±1,±φ,0), (±φ,0,±1)
verts = []
for s1 in (1,-1):
    for s2 in (1,-1):
        verts.append((0.0, s1*1.0, s2*phi))
        verts.append((s1*1.0, s2*phi, 0.0))
        verts.append((s2*phi, 0.0, s1*1.0))
print('二十面體頂點數:', len(verts))
print()
# K4(u) = ux^4+uy^4+uz^4 - 3/5 （單位球上）
def K4(u):
    n = math.sqrt(sum(x*x for x in u))
    v = [x/n for x in u]
    return v[0]**4 + v[1]**4 + v[2]**4 - 0.6
s = sum(K4(v) for v in verts)/len(verts)
print('二十面體 12 頂點上的 <K4> = %.6e  （應為 0，因 5-design 使 Y4 平均為零）' % s)
print()
print('=== 對照：立方體 8 頂點 ===')
cube = [(sx,sy,sz) for sx in (1,-1) for sy in (1,-1) for sz in (1,-1)]
sc = sum(K4(v) for v in cube)/len(cube)
print('立方體 8 頂點上的 <K4> = %+.6f  （≠ 0，這就是 Z3 的立方破缺來源）' % sc)
print('  （立方體每軸 |u_i| = 1/√3 ⇒ K4 = 3·(1/9) - 3/5 = 1/3 - 0.6 = -0.2667）')