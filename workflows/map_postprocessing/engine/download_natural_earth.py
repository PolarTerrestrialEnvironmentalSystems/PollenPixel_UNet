"""Fetch only the requested Natural Earth 50m land dataset with source receipts."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent.parent/'predictions/water_postprocessing/source'
REQUESTED='https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/50m/physical/ne_50m_land.zip'
CDN='https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip'


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    target=ROOT/'ne_50m_land.zip'
    if target.exists():raise FileExistsError(target)
    attempts=[]
    for url in [REQUESTED,CDN]:
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(request,timeout=60) as response:
                data=response.read(16*1024*1024);resolved=response.geturl()
            temporary=target.with_suffix('.zip.partial')
            with temporary.open('xb') as stream:stream.write(data)
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip():raise ValueError('ZIP CRC check failed')
                names=archive.namelist()
                if not all('ne_50m_land'+suffix in names for suffix in ['.shp','.shx','.dbf','.prj']):
                    raise ValueError('Wrong or incomplete shapefile archive')
                metadata={n:archive.read(n).decode('utf-8-sig').strip() for n in names if n.lower().endswith('.version.txt')}
            temporary.replace(target)
            receipt=dict(requested_url=REQUESTED,download_url=url,resolved_url=resolved,
                documentation='https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-land/',
                same_dataset='Natural Earth 50m physical ne_50m_land; no substitute dataset',
                bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),metadata=metadata,earlier_attempts=attempts)
            (ROOT/'ne_50m_land.source.json').write_text(json.dumps(receipt,indent=2)+'\n')
            print(json.dumps(receipt,indent=2));return
        except Exception as error:
            attempts.append(dict(url=url,error=str(error)));print(attempts[-1],flush=True)
            temporary=target.with_suffix('.zip.partial')
            if temporary.exists():temporary.unlink()
    raise RuntimeError('Requested Natural Earth download failed: '+str(attempts))


if __name__=='__main__':main()
