from pathlib import Path
def edit(name,old,new):
    p=Path('code')/(name+'.py')
    s=p.read_text()
    assert s.count(old)==1,(name,old)
    p.write_text(s.replace(old,new))
edit('start_node','HCCL_INTRA_ROCE_ENABLE="1"', 'HCCL_INTRA_ROCE_ENABLE="0", HCCL_INTRA_PCIE_ENABLE="1"')
edit('dual_load','valid[i] = (k,a,z)','if own not in here and os.path.exists(os.path.join(os.path.dirname(__file__),"SELF")): continue\n                valid[i] = (k,a,z)')
edit('dual_load','future = pool.submit(get,rid,local,rows,log) if local else None', '''future = pool.submit(get,rid,local,rows,log) if local else None
    if "-check-" in rid and future:
        future.result()''')
edit('dual_load','result = worker.m_store.get(k,a,z)','''if "-check-" in rid:
            from path_probe import measured
            result = measured(worker.m_store,k,a,z,"peer")
        else:
            result = worker.m_store.get(k,a,z)''')
edit('observations','return backend.put(keys, addrs, sizes)','''result = backend.put(keys, addrs, sizes)
        if "-check-" in req.req_id and trace.role=="decode" and keys:
            from path_probe import self_read
            self_read(backend,keys,addrs,sizes)
        return result''')
