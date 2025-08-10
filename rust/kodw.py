import requests, json, csv
from urllib.parse import urlparse

post_url = 'https://www.tiktok.com/@asumsico/video/7478207397870193928?_r=1&_t=ZS-8wCm0s43WLK'
path_parts = urlparse(post_url).path.strip('/').split('/')
post_id = path_parts[-1]

headers = {
    'accept': '*/*',
    'accept-language': 'en-US,en;q=0.9,fa;q=0.8',
    'cache-control': 'no-cache',
    'pragma': 'no-cache',
    'priority': 'u=1, i',
    'referer': 'https://www.tiktok.com/explore',
    'sec-ch-ua': '"Google Chrome";v="129", "Not=A?Brand";v="8", "Chromium";v="129"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"Windows"',
    'sec-fetch-dest': 'empty',
    'sec-fetch-mode': 'cors',
    'sec-fetch-site': 'same-origin',
    'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36'
}

comments = []

curs = 0

def req(post_id, curs):
    url = f'https://www.tiktok.com/api/comment/list/?aid=1988&count=20&cursor={curs}&aweme_id={post_id}'
    response = requests.get(url=url, headers=headers)
    info = response.text
    raw_data = json.loads(info)
    print(f'we are on {curs} cursor')
    return raw_data

def parser(data):
    comment = data.get('comments', [])
    for cm in comment:
        text = cm.get('share_info', {}).get('desc') or cm.get('text', '')
        comments.append({'comment': text})
    return data

while True:
    raw_data = req(post_id, curs)
    same_data = parser(raw_data)
    if same_data.get('has_more') == 1:
        curs += 20
        print('moving to the next cursor')
    else:
        print('no more comments available')
        break

# Simpan ke CSV
with open('output_4.csv', mode='w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=['comment'])
    writer.writeheader()
    writer.writerows(comments)

print("\nData telah disimpan dalam format CSV.")

