"""Exact Apriori and conditional FP-Growth with native, lossless ZDD output.

Graphillion stores/manipulates families; mining is explicitly implemented below.
No samples, max_len, maximal-only output, or changed support thresholds.
"""
from collections import Counter
import gzip,json,hashlib
from graphillion import setset
EMPTY=setset()
UNIT=setset([set()])
DIMENSION=0

def configure(d):
    global DIMENSION
    if DIMENSION!=d:
        setset.set_universe(range(d));DIMENSION=d

class ZDD:
    @staticmethod
    def normalize(root):
        if isinstance(root,int):return EMPTY if root==0 else UNIT
        return root
    def powerset(self,items):
        return setset({'exclude':list(set(range(DIMENSION))-set(items))})
    def op(self,mode,a,b):
        a,b=self.normalize(a),self.normalize(b)
        if mode=='union':return a|b
        if mode=='intersect':return a&b
        if mode=='difference':return a-b
        raise ValueError(mode)
    def force(self,root,item):
        result=self.normalize(root).copy();result.add(item);return result
    def count(self,root):return self.normalize(root).len()
    def node_count(self,root):
        return sum(len(line.split())==4 for line in self.normalize(root).dumps().splitlines())
    def histogram(self,root):
        total=self.count(root);counts=[];found=0;k=0
        while found<total:
            count=root.set_size(k).len();counts.append(count);found+=count;k+=1
        return tuple(counts)
    def fingerprint(self,root):
        hashes={'B':hashlib.sha256(b'empty-family').digest(),
                'T':hashlib.sha256(b'empty-set').digest()};last=None
        for line in self.normalize(root).dumps().splitlines():
            parts=line.split()
            if len(parts)==4:
                node,var,lo,hi=parts
                hashes[node]=hashlib.sha256(int(var).to_bytes(4,'little')+hashes[lo]+hashes[hi]).digest()
                last=node
            elif len(parts)==1 and parts[0] in hashes:last=parts[0]
        if last is None:raise ValueError('Unrecognized native ZDD dump')
        return hashes[last].hex()
    def save(self,path,root,items,meta):
        with gzip.open(path,'wt',encoding='utf-8') as f:
            json.dump({'format':'graphillion-zdd-v1','items':items,'zdd':root.dumps(),'metadata':meta},f)
        return root
    def iterate(self,root):yield from self.normalize(root)
    @staticmethod
    def load_archive(archive):
        configure(len(archive['items']))
        assert archive['format']=='graphillion-zdd-v1'
        return setset.loads(archive['zdd'])
    def clear(self):pass

def encode(rows):
    counts=Counter(x for row in rows for x in set(row))
    items=sorted(counts,key=lambda x:(-counts[x],x))
    configure(len(items));rank={x:i for i,x in enumerate(items)}
    return items,[sorted({rank[x] for x in row}) for row in rows]

def support_index(rows,progress=None):
    # Vertical transaction-ID index plus lossless support-positive family.
    # No frequent family for thresholds >1 is computed here.
    observed=EMPTY.copy();vertical=[0]*DIMENSION;z=ZDD()
    for tid,row in enumerate(rows):
        for item in row:vertical[item]|=1<<tid
        observed|=z.powerset(row)
        if progress and (tid+1)%1000==0:progress(tid+1,observed.len()-1)
    return {'observed':observed,'vertical':vertical},None

def symbolic_apriori(index,unused_root,minimum,d,progress=None):
    from itertools import groupby,combinations
    configure(d);z=ZDD();result=EMPTY.copy();stats=[]
    if minimum==1:
        # Every observed pattern and all its subsets qualify. This is the
        # exact simplification of Apriori candidate join+prune at count one.
        observed=index['observed'];k=1;accounted=0;total=observed.len()-1
        while accounted<total:
            level=observed.set_size(k)
            count=level.len()
            if not count:break
            result|=level;accounted+=count
            stats.append({'k':k,'frequent':count})
            if progress:progress(stats[-1],accounted)
            k+=1
        assert accounted==total
    else:
        # Standard breadth-first Apriori with a vertical support-count oracle.
        # Only adjacent levels retain TID bitsets; complete output is unioned
        # into a native ZDD, without retaining every Python frozenset.
        current={(i,):mask for i,mask in enumerate(index['vertical']) if mask.bit_count()>=minimum}
        k=1;accounted=0
        while current:
            family=setset([set(pattern) for pattern in current])
            result|=family;accounted+=len(current)
            stats.append({'k':k,'frequent':len(current)})
            if progress:progress(stats[-1],accounted)
            following={}
            for prefix,group in groupby(sorted(current),key=lambda t:t[:-1]):
                members=list(group)
                for left,right in combinations(members,2):
                    candidate=left+(right[-1],)
                    # Removing either last item gives the two known parents.
                    # Check EVERY remaining k-subset before counting support.
                    if not all(candidate[:j]+candidate[j+1:] in current for j in range(k-1)):continue
                    mask=current[left]&current[right]
                    if mask.bit_count()>=minimum:following[candidate]=mask
            current=following;k+=1
    return z,result,stats

def symbolic_fpgrowth(rows,minimum,d,progress=None):
    from mlxtend.frequent_patterns.fpcommon import FPTree
    configure(d);freq=Counter(i for row in rows for i in row)
    keep=sorted((i for i in freq if freq[i]>=minimum),key=lambda i:(freq[i],i))
    ranks={i:j for j,i in enumerate(keep)};tree=FPTree(ranks)
    for row in rows:
        tree.insert_itemset(sorted((i for i in row if i in ranks),key=ranks.get,reverse=True))
    z=ZDD();memo={};calls=0
    def signature(tree):
        def walk(node):return tuple((i,c.count,walk(c)) for i,c in sorted(node.children.items()))
        return walk(tree.root)
    def mine(tree):
        nonlocal calls
        if not tree.nodes:return EMPTY.copy()
        sig=signature(tree)
        if sig in memo:return memo[sig]
        calls+=1
        if progress and calls%10000==0:progress(calls,len(memo))
        if tree.is_path():out=z.powerset(tree.nodes)-UNIT
        else:
            out=EMPTY.copy()
            for item in tree.nodes:
                conditional=tree.conditional_tree(item,minimum)
                out|=z.force(UNIT|mine(conditional),item)
        memo[sig]=out;return out
    root=mine(tree)
    return z,root,{'conditional_states':calls,'cached_states':len(memo)}

def support_of(pattern,rows):
    s=set(pattern)
    return sum(s.issubset(row) for row in rows)

def fp_worker(input_path,output_path,minimum):
    """Fresh native ZDD manager per FP benchmark; startup/I/O timed separately."""
    import time
    from pathlib import Path
    data=json.loads(Path(input_path).read_text(encoding='utf-8'))
    configure(len(data['items']))
    started=time.perf_counter()
    z,root,states=symbolic_fpgrowth(data['rows'],minimum,len(data['items']),
        lambda calls,cached:print(f'  FP conditional states: {calls:,}',flush=True))
    seconds=time.perf_counter()-started
    result={'min_count':minimum,'itemsets':z.count(root),'seconds':seconds,
            'fingerprint':z.fingerprint(root),**states}
    z.save(output_path,root,data['items'],result)
    Path(str(output_path)+'.metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"  FP complete: {result['itemsets']:,} itemsets; {seconds:.3f} s",flush=True)

if __name__=='__main__':
    import sys
    if len(sys.argv)==5 and sys.argv[1]=='--fp-worker':
        fp_worker(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    else:raise SystemExit('Usage: symbolic_mining.py --fp-worker input.json output.zdd.json.gz min_count')
