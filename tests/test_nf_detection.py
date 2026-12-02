import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,pytest
from flowscope.nf_detection import normalize,truth_values,input_aliases,read_page,input_batches,score_components,canonical_table
from flowscope.nf_service_density import fit_service


def flows():
    return pd.DataFrame({'IPV4_SRC_ADDR':['a','b'],'IPV4_DST_ADDR':['b','a'],'PROTOCOL':[6.,17.],'L4_DST_PORT':[80.,53.],'MIN_TTL':[31.,63.],'MAX_TTL':[32.,64.]})


def test_nf_required_schema_rejects_missing_and_unparseable_numeric_but_allows_unlabeled_files():
    frame=flows();assert pd.isna(truth_values(frame)).all()
    with pytest.raises(ValueError,match='缺少'):normalize(frame.drop(columns='MIN_TTL'))
    broken=frame.astype(object);broken.loc[0,'PROTOCOL']='not-a-number'
    with pytest.raises(ValueError,match='PROTOCOL'):normalize(broken)
    with pytest.raises(ValueError,match='Label'):truth_values(frame.assign(Label=[0,9]))


def test_nf_score_ignores_labels_and_decomposition_reconstructs_frozen_formula():
    training=flows();model=fit_service(training,['PROTOCOL','L4_DST_PORT','MIN_TTL','MAX_TTL'])
    frame=training.copy();frame.loc[1,'IPV4_SRC_ADDR']='new-host';frame['id']=7;frame['Label']=[1,0]
    score,pair,joint,novelty,service=score_components(model,frame)
    changed=frame.assign(id=999,Label=[0,1]);np.testing.assert_array_equal(score_components(model,changed)[0],score)
    assert pair.tolist()==[1,0] and novelty.tolist()==[0.,1.]
    residual=score.astype(float)-novelty-service;np.testing.assert_allclose(novelty+service+residual,score,rtol=0,atol=1e-15)


def test_nf_export_column_aliases_preserve_colliding_original_fields_and_page_positions(tmp_path):
    aliases=input_aliases(['id','prediction','input_prediction','row_number'],['prediction','row_number'])
    assert len(set(aliases.values()))==4 and aliases['prediction']!='prediction'
    path=tmp_path/'rows.parquet';source=pd.DataFrame({'row_number':[1,2,3,4],'id':[7,7,7,7],'truth':pd.array([None,1,None,0],dtype='Int8')})
    with pq.ParquetWriter(path,pa.Table.from_pandas(source).schema) as writer:
        writer.write_table(pa.Table.from_pandas(source.iloc[:2],preserve_index=False));writer.write_table(pa.Table.from_pandas(source.iloc[2:],preserve_index=False))
    rows=read_page(path,1,2);assert [r['row_number'] for r in rows]==[2,3] and rows[1]['truth'] is None


def test_nf_parquet_batches_keep_nullable_extra_field_schema(tmp_path):
    path=tmp_path/'nullable.parquet';table=pa.table({'id':pa.array([None]*100000+[2],type=pa.int64())})
    with pq.ParquetWriter(path,table.schema) as writer:
        writer.write_table(table.slice(0,100000));writer.write_table(table.slice(100000,1))
    batches=list(input_batches(path));assert len(batches)==2
    assert pa.Table.from_pandas(batches[0],preserve_index=False).schema==pa.Table.from_pandas(batches[1],preserve_index=False).schema


def test_nf_arrow_dictionary_input_remains_readable_by_standard_pandas(tmp_path):
    source=tmp_path/'source.parquet';output=tmp_path/'output.parquet'
    pd.DataFrame({'IPV4_SRC_ADDR':pd.Categorical(['host-a','host-b'])}).to_parquet(source,index=False)
    batch=next(input_batches(source));table=canonical_table(batch);assert not table.schema.metadata
    pq.write_table(table,output)
    assert pd.read_parquet(output).IPV4_SRC_ADDR.tolist()==['host-a','host-b']
    assert read_page(output,1,1)[0]['IPV4_SRC_ADDR']=='host-b'


def test_nf_categorical_ip_normalization_handles_missing_without_new_category_error():
    frame=flows();frame['IPV4_SRC_ADDR']=pd.Categorical(['a',None]);frame['IPV4_DST_ADDR']=pd.Categorical(['b',''])
    normalized=normalize(frame)
    assert normalized.IPV4_SRC_ADDR.tolist()==['a','0'] and normalized.IPV4_DST_ADDR.tolist()==['b','0']
