"""Optional independent replay of the substring filter on local ACL event HTML."""
import argparse
import re
from pathlib import Path

from lxml import html
from reproduce import read, unique


def screen(directory):
    results = {}
    for venue in ('eacl', 'acl', 'emnlp'):
        root = html.fromstring((directory / (venue + '.html')).read_text(encoding='utf-8'))
        abstracts = {
            node.get('id')[9:].replace('--', '.'): node.text_content().strip()
            for node in root.xpath('//div[starts-with(@id,"abstract-")]')
        }
        pattern = re.compile(r'2026\.(?:' + venue + r'-(?:long|short|main)|findings-' + venue + r')\.[1-9]\d*')
        for link in root.xpath('//strong/a[@class="align-middle"]'):
            sid = link.get('href').strip('/')
            if not pattern.fullmatch(sid):
                continue
            title, abstract = link.text_content(), abstracts.get(sid, '')
            results[sid] = dict(anthology_id=sid, abstract_present=str(int(bool(abstract))),
                                title_hit=str(int('sql' in title.lower())),
                                abstract_hit=str(int('sql' in abstract.lower())))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html_directory', type=Path)
    actual = screen(parser.parse_args().html_directory)
    saved = unique(read('screen'), 'anthology_id')
    changed = sorted(k for k in set(actual) | set(saved) if saved.get(k) != actual.get(k))
    if changed:
        raise SystemExit(f'{len(changed)} record differences. First 20: {changed[:20]}')
    print(f'PASS: all {len(actual)} screening records agree.')
