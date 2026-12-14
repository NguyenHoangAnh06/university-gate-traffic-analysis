"""Fetch official TrafficCAM validation pairs directly from the publisher ZIP."""
import io
import json
import os
import re
import subprocess
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath

ROOT=Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/trafficcam"
URL="https://drive.usercontent.google.com/download?id=1h4oUqECDF05vSYMkYgz0aUc_RRzHlh3e&export=download&confirm=t"
LENGTH=2020305572
BLOCK=8*1024**2


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.cache=OrderedDict()

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos=(0,self.pos,LENGTH)[whence]+offset
        return self.pos

    def block(self, start):
        if start not in self.cache:
            end=min(start+BLOCK,LENGTH)-1
            headers=ROOT/"validate_range.headers"
            data=subprocess.check_output(["curl.exe","-fsS","--retry","2","--max-time","60",
                                          "-r",f"{start}-{end}","-D",str(headers),URL])
            actual=re.findall(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)",headers.read_text())
            if not actual or tuple(map(int,actual[-1]))!=(start,end,LENGTH) or len(data)!=end-start+1:
                raise IOError(f"Incorrect range response for {start}-{end}")
            self.cache[start]=data
        self.cache.move_to_end(start)
        if len(self.cache)>12:
            self.cache.popitem(last=False)
        return self.cache[start]

    def read(self, size=-1):
        end=LENGTH if size<0 else min(LENGTH,self.pos+size)
        parts=[]
        while self.pos<end:
            start=(self.pos//BLOCK)*BLOCK
            stop=min(end,start+BLOCK)
            parts.append(self.block(start)[self.pos-start:stop-start])
            self.pos=stop
        return b"".join(parts)


def main():
    with zipfile.ZipFile(ROOT/"splits.zip") as splits:
        lines=splits.read("splits/benchmark/val.txt").decode("utf-8-sig").splitlines()
    wanted={PurePosixPath(line.strip()).parts[-2:]:line.strip() for line in lines if line.strip()}
    assert len(wanted)==210
    temp=ROOT/"official_val.partial.zip"
    with zipfile.ZipFile(RemoteZip()) as remote, zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as output:
        members=[]
        for member in remote.infolist():
            path=PurePosixPath(member.filename)
            if len(path.parts)>=2 and path.suffix in (".jpg",".json") and (path.parent.name,path.stem) in wanted and "__MACOSX" not in path.parts:
                members.append((member,f"{path.parent.name}/{path.name}"))
        assert len(members)==420 and len({name for _,name in members})==420,len(members)
        for i,(member,name) in enumerate(sorted(members,key=lambda p:p[0].header_offset),1):
            output.writestr(name,remote.read(member))
            if i%60==0:
                print(f"{i}/420 validation files",flush=True)
    with zipfile.ZipFile(temp) as z:
        assert len(z.namelist())==420 and z.testzip() is None
    temp.replace(ROOT/"official_val.zip")
    print("Saved publisher TrafficCAM validation ZIP with 210 complete pairs.")


if __name__=="__main__":
    main()
