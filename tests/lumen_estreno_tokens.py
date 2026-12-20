"""Compare only submitted command text for equivalent outputs, including kit export."""
import json
import tiktoken

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    codec=tiktoken.get_encoding('o200k_base')
    summary={}
    for name,source in [('from_line'," 'Luz Eli muelle cuerdas+asiente+pulso' --cpu 292"),
                        ('from_set',' set')]:
        for directed in (False,True):
            request=('./toma'+source+' -o set && ') if name=='from_line' else ''
            request+='./actuar set --solapa'+(' --contraplano' if directed else '')+' -o actuacion'
            if directed:
                request+=' && ./parpadeo set actuacion -o apertura'
            request+=' && ./estreno set actuacion'+(' apertura' if directed else '')+' --master -o kit'
            compact='./estreno'+source+' --solapa'+('' if directed else ' --natural')+' --master -o cine'
            a,b=map(lambda s:len(codec.encode_ordinary(s)),(request,compact))
            assert 0<b<a
            summary[name+('_directed' if directed else '_natural')]=dict(
                commands=[request,compact],tokens=[a,b],saved_percent=round(100*(a-b)/a,1))
    for name,source in [('line', " 'Luz Eli muelle cuerdas+asiente+pulso' --cpu 292"),('set',' set')]:
        prefix=('./toma'+source+' -o set && ') if name=='line' else ''
        long=(prefix+'./actuar set --contraplano --pivote -o a && ./parpadeo set a -o p'
              +' && ./iris set a --arco --film -o i && ./estreno set a p --iris i --master -o kit')
        short='./estreno'+source+' --pivote --arco --master -o cine'
        a,b=(len(codec.encode_ordinary(s)) for s in (long,short))
        assert 0<b<a
        summary['pivot_arc_'+name]=dict(commands=[long,short],tokens=[a,b],saved_percent=round(100*(a-b)/a,1))
    for mode,opts in [('iris',''),('iris_inner',' --anillo')]:
        suffix=opts+' --film -o ojos'
        long='./iris cine/set cine/actuacion'+suffix
        short='./iris cine'+suffix
        a,b=(len(codec.encode_ordinary(s)) for s in (long,short))
        assert 0<b<a
        summary[mode]=dict(commands=[long,short],tokens=[a,b],saved_percent=round(100*(a-b)/a,1))
    for label,prefix in [('join',''),('arc_and_join','./iris cine/set cine/actuacion --arco --film -o arco && ')]:
        suffix=' --iris arco --master -o final'
        long=prefix+'./estreno cine/set cine/actuacion cine/apertura'+suffix
        short=prefix.replace('cine/set cine/actuacion','cine')+'./estreno cine'+suffix
        a,b=(len(codec.encode_ordinary(s)) for s in (long,short))
        assert 0<b<a
        summary[label]=dict(commands=[long,short],tokens=[a,b],saved_percent=round(100*(a-b)/a,1))
    print(json.dumps(dict(codec=codec.name,tiktoken=tiktoken.__version__,counts=summary),separators=(',',':')))
