"""Verify published package metadata and public links before configuring downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from data_packages import ROOT, metadata, read


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def verify_record(record, catalog, archives, opener=urllib.request.urlopen):
    if record.get('metadata', {}).get('access_right') != 'open':
        raise ValueError('Dataset files are not marked publicly accessible')
    if not record.get('doi') or not record.get('conceptdoi'):
        raise ValueError('Published version/concept DOI metadata is missing')
    files = {item['key']: item for item in record['files']}
    checks = {}
    urls = {}
    for package in read(catalog)['packages']:
        entry, _, _ = metadata(catalog, package)
        archive = entry['archive']
        remote = files.get(archive['filename'])
        if remote is None or remote['size'] != archive['bytes']:
            raise ValueError(f'Published file missing or size differs: {archive["filename"]}')
        path = archives / archive['filename']
        if path.stat().st_size != archive['bytes']:
            raise ValueError('Local archive size differs from catalog')
        print(f'Checking local SHA-256 and Zenodo MD5: {path.name}', flush=True)
        md5, sha256 = hashlib.md5(usedforsecurity=False), hashlib.sha256()
        with path.open('rb') as stream:
            prefix = stream.read(64)
            md5.update(prefix); sha256.update(prefix)
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                md5.update(block); sha256.update(block)
        if sha256.hexdigest() != archive['sha256'] or remote['checksum'] != 'md5:' + md5.hexdigest():
            raise ValueError(f'Published/local archive checksum differs: {path.name}')
        url = remote['links']['self']
        if not url.startswith(f'https://zenodo.org/api/records/{record["id"]}/files/'):
            raise ValueError('File link does not belong to this versioned Zenodo record')
        # Use the same anonymous, ordinary GET as the downloader. Read only the
        # ZIP header; full remote integrity is checked by matching Zenodo's MD5
        # to the local bytes whose SHA-256 is independently pinned in the catalog.
        with opener(url, timeout=60) as response:
            if response.status != 200 or int(response.headers['Content-Length']) != archive['bytes']:
                raise ValueError('Public file response status/size differs')
            if response.read(64) != prefix or not prefix.startswith(b'PK\x03\x04'):
                raise ValueError('Public URL does not return the expected ZIP data')
            resolved_url = response.geturl()
        urls[package] = url
        checks[package] = dict(filename=path.name, bytes=archive['bytes'], sha256=sha256.hexdigest(),
                               published_md5=remote['checksum'], public_get_status=200,
                               download_url=url, resolved_url=resolved_url,
                               public_probe_bytes=64)
    return dict(passed=True, record_id=record['id'], doi=record['doi'], concept_doi=record['conceptdoi'],
                record_url=record['links']['self_html'], files=checks,
                method='Published sizes/MD5 matched to local full-file MD5 and pinned SHA-256; anonymous ZIP-header GET probes passed',
                note='The complete public ZIPs were not downloaded again; the downloader checks full SHA-256 on every download'), urls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=int, default=25383933)
    parser.add_argument('--archives', type=Path, default=ROOT / 'dist/data-packages')
    parser.add_argument('--configure', action='store_true')
    args = parser.parse_args()
    catalog = ROOT / 'data-packages/catalog.json'
    record = get_json(f'https://zenodo.org/api/records/{args.record}')
    report, urls = verify_record(record, catalog, args.archives)
    if args.configure:
        data = read(catalog)
        for package, url in urls.items():
            data['packages'][package]['download_url'] = url
        data['dataset'] = dict(doi=record['doi'], doi_url='https://doi.org/'+record['doi'],
                               record_url=record['links']['self_html'], record_id=record['id'],
                               concept_doi=record['conceptdoi'], concept_doi_url='https://doi.org/'+record['conceptdoi'],
                               data_release=data['release'], publication_status='published',
                               download_links_verified=True,
                               verification_report='provenance/zenodo_download_verification.json')
        catalog.write_bytes((json.dumps(data, indent=2)+'\n').encode())
    output = ROOT / 'provenance/zenodo_download_verification.json'
    output.write_bytes((json.dumps(report, indent=2)+'\n').encode())
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
