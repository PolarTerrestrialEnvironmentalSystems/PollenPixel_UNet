"""Verify publication metadata and public-link handling without network access."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import build_data_packages as builder
import verify_zenodo_publication as publication


class Response(io.BytesIO):
    status = 200

    def __init__(self, content, url, size):
        super().__init__(content)
        self.url = url
        self.headers = {'Content-Length':str(size)}

    def geturl(self):
        return self.url


class ZenodoPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.directory = self.root/'data-packages'; self.directory.mkdir()
        (self.root/'provenance').mkdir()
        self.archives = self.root/'archives'; self.archives.mkdir()
        source = self.root/'input.tif'; source.write_bytes(b'original input bytes')
        files = [dict(path='environment.tif', source=str(source),bytes=source.stat().st_size,sha256=builder.sha(source))]
        with contextlib.redirect_stdout(io.StringIO()):
            entry,_ = builder.archive('shared-inputs','test',files,[],self.archives,self.directory,{})
        self.archive = self.archives/entry['archive']['filename']
        self.catalog = self.directory/'catalog.json'
        self.catalog.write_bytes(builder.encoded(dict(schema_version=1,release='test',packages={'shared-inputs':entry})))
        self.url = 'https://zenodo.org/api/records/25383933/files/'+self.archive.name+'/content'
        self.record = dict(id=25383933,doi='10.5281/zenodo.25383933',conceptdoi='10.5281/zenodo.25383932',
            metadata=dict(access_right='open'),links=dict(self_html='https://zenodo.org/records/25383933'),
            files=[dict(key=self.archive.name,size=self.archive.stat().st_size,
                        checksum='md5:'+hashlib.md5(self.archive.read_bytes()).hexdigest(),links=dict(self=self.url))])

    def tearDown(self):
        self.temporary.cleanup()

    def opener(self, url, timeout):
        self.assertEqual(url,self.url)
        self.assertEqual(timeout,60)
        return Response(self.archive.read_bytes()[:64],url,self.archive.stat().st_size)

    def check(self, record):
        with contextlib.redirect_stdout(io.StringIO()):
            return publication.verify_record(record,self.catalog,self.archives,opener=self.opener)

    def test_versioned_links_and_concept_doi_are_distinguished(self):
        report,urls = self.check(self.record)
        self.assertTrue(report['passed'])
        self.assertEqual(report['doi'],'10.5281/zenodo.25383933')
        self.assertEqual(report['concept_doi'],'10.5281/zenodo.25383932')
        self.assertEqual(urls['shared-inputs'],self.url)
        self.assertEqual(report['files']['shared-inputs']['public_probe_bytes'],64)

    def test_mismatching_uploaded_checksum_or_size_is_rejected(self):
        for field,value in [('checksum','md5:'+'0'*32),('size',1)]:
            record = copy.deepcopy(self.record); record['files'][0][field]=value
            with self.assertRaises(ValueError):
                self.check(record)

    def test_html_or_wrong_record_url_is_rejected(self):
        record = copy.deepcopy(self.record)
        record['files'][0]['links']['self']='https://zenodo.org/api/records/999/files/x/content'
        with self.assertRaises(ValueError): self.check(record)
        def html(url,timeout):
            return Response(b'<html>not a zip</html>',url,self.archive.stat().st_size)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            publication.verify_record(self.record,self.catalog,self.archives,opener=html)

    def test_configuration_updates_only_after_verification(self):
        original = publication.verify_record
        argv=['verify_zenodo_publication.py','--archives',str(self.archives),'--configure']
        with patch.object(publication,'ROOT',self.root), patch.object(publication,'get_json',return_value=self.record), \
             patch.object(publication,'verify_record',side_effect=lambda r,c,a: original(r,c,a,opener=self.opener)), \
             patch.object(sys,'argv',argv), contextlib.redirect_stdout(io.StringIO()):
            publication.main()
        catalog=json.loads(self.catalog.read_text())
        self.assertEqual(catalog['packages']['shared-inputs']['download_url'],self.url)
        self.assertEqual(catalog['dataset']['publication_status'],'published')
        self.assertTrue((self.root/'provenance/zenodo_download_verification.json').is_file())


if __name__ == '__main__':
    unittest.main()
