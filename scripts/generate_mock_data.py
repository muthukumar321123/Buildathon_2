"""Generate deterministic, fictional CommercePilot demo data. Run from project root."""
from pathlib import Path
from datetime import date, timedelta
import random
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
KB = ROOT / 'knowledge_base'
R = random.Random(42)
TODAY = date.today()
CATEGORIES = {
 'Smartphones': (12000, 75000, 'RAM', ['6 GB','8 GB','12 GB'], 'USB-C charging; Wi-Fi; Bluetooth', 'Insert SIM, charge and follow setup wizard.', 'Check network settings and restart.', 'USB-C chargers and compatible cases', 'No guaranteed waterproofing'),
 'Laptops': (30000, 120000, 'RAM', ['8 GB','16 GB','32 GB'], 'SSD storage; Wi-Fi; USB ports', 'Connect power and complete operating system setup.', 'Check power adapter and restart.', 'USB mice and keyboards', 'Not designed for every high-end game'),
 'Headphones & Earbuds': (1500, 18000, 'Battery life', ['12 hours','24 hours','36 hours'], 'Bluetooth audio; microphone; rechargeable battery', 'Charge, enable pairing and select the device.', 'Forget the Bluetooth device and pair again.', 'Bluetooth-enabled phones and laptops', 'Battery life varies with volume'),
 'Smartwatches': (2500, 25000, 'Battery life', ['2 days','5 days','7 days'], 'Activity tracking; Bluetooth notifications', 'Charge and pair with the companion app.', 'Check Bluetooth and app permissions.', 'Android and iOS phones with compatible app', 'Not a medical diagnostic device'),
 'Televisions': (18000, 100000, 'Screen size', ['43 inch','55 inch','65 inch'], 'HDMI; Wi-Fi; streaming apps', 'Connect power and configure network and inputs.', 'Check HDMI input and network connection.', 'HDMI streaming devices and soundbars', 'Streaming subscriptions sold separately'),
 'Cameras': (15000, 90000, 'Resolution', ['20 MP','24 MP','32 MP'], 'Photo and video capture; removable storage', 'Charge battery and insert compatible memory card.', 'Check battery and memory card seating.', 'Compatible SD cards and tripods', 'Memory card may be sold separately'),
 'Computer Accessories': (500, 9000, 'Connection', ['USB-A','USB-C','Bluetooth'], 'Desktop input accessory; plug-and-play where supported', 'Connect using the listed interface.', 'Reconnect and check device settings.', 'Computers supporting the listed interface', 'Some advanced functions require drivers'),
 'Gaming Accessories': (1200, 15000, 'Connection', ['USB-A','USB-C','Bluetooth'], 'Gaming input controls; ergonomic design', 'Connect and configure controls in the game.', 'Check game controller settings and reconnect.', 'PC games supporting the listed interface', 'Console compatibility is not guaranteed'),
 'Home Appliances': (3000, 35000, 'Capacity', ['2 L','4 L','6 L'], 'Countertop air fryer; timer; temperature control', 'Place on a stable heat-resistant surface and follow manual.', 'Switch off and check power and basket placement.', 'Heat-resistant accessories matching basket size', 'Do not immerse electrical components in water'),
 'Smart Home Devices': (1000, 12000, 'Connectivity', ['Wi-Fi','Bluetooth','Wi-Fi and Bluetooth'], 'Indoor smart lighting; app control', 'Install according to manual and pair in the app.', 'Check network and reset according to manual.', 'Compatible mobile app and indoor fittings', 'Not intended for outdoor use'),
}

def write_xlsx(name, rows):
    path = DATA / name
    wb = Workbook(); ws = wb.active; ws.title = name.removesuffix('.xlsx')
    headers = list(rows[0]) if rows else ["customer_id", "product_id", "quantity", "unit_price"]
    ws.append(headers)
    for row in rows: ws.append(list(row.values()))
    for cell in ws[1]:
        cell.font = Font(bold=True, color='FFFFFF'); cell.fill = PatternFill('solid', fgColor='243B53')
    ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
    for col in ws.columns:
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(65, max(14, max(len(str(c.value or '')) for c in col)+2))
    wb.save(path)

def main():
    for p in [DATA, KB/'products', KB/'buying_guides', KB/'policies']: p.mkdir(parents=True, exist_ok=True)
    targets = [DATA/n for n in ('products.xlsx','customers.xlsx','orders.xlsx','cart.xlsx')]
    if any(p.exists() for p in targets):
        raise SystemExit('Existing Excel data detected. Generator stopped to protect your data. Back up and remove all four workbooks only if you intend to reset the demo.')
    products=[]; customers=[]; orders=[]; cart=[]
    brands=['NovaPeak','AstraVale','ZenOrbit','PixelHarbor','VoltNest']
    for ci,(category, cfg) in enumerate(CATEGORIES.items()):
        low,high,spec,options,features,setup,fix,compat,limit=cfg
        for j in range(10):
            pid=f'PROD-{ci*10+j+1:03d}'; brand=brands[j%5]; name=f'{brand} {category} {j+1:02d}'; value=options[j%3]
            price=R.randrange(low//100,high//100+1)*100; warranty=12 if j%3 else 24
            p=dict(product_id=pid,name=name,brand=brand,category=category,price=price,stock=R.randint(15,100),specifications=f'{spec}: {value}; {features}',warranty_months=warranty,compatibility=compat,limitations=limit)
            products.append(p)
            qa=[('What are the key features?',p['specifications']),('What is the main specification?',f'{spec}: {value}.'),('How do I set it up?',setup),('How do I troubleshoot it?',fix),('What is it compatible with?',compat),('What are its limitations?',limit),('What warranty is included?',f'{warranty} months for manufacturing defects under the demo warranty policy.'),('Who should buy this product?',f'Customers seeking {category.lower()} with {spec.lower()} of {value}; check compatibility and limitations before buying.'),('How do I maintain it?','Follow the supplied manual; keep it clean and dry unless the manual explicitly permits water exposure.'),('What is the return policy?','Eligible items may be returned within 7 days of delivery under the demo return policy. Contact support for exceptions.')]
            text=f'# {name}\n\nProduct ID: {pid}\nCategory: {category}\nBrand: {brand}\n\n'+'\n\n'.join(f'## Q{i}: {q}\n{a}' for i,(q,a) in enumerate(qa,1))+'\n\nFor current price and availability, consult the live product catalogue.\n'
            (KB/'products'/f'{pid}.md').write_text(text,encoding='utf-8')
        (KB/'buying_guides'/f'category_{ci+1:02d}.md').write_text(f'# Buying guide: {category}\nCompare {spec.lower()}, budget, compatibility, warranty and limitations.\nTypical catalogue features: {features}.\nCompatibility considerations: {compat}.\nCheck current prices and stock in the catalogue.\n',encoding='utf-8')
    for i in range(1,51):
        customers.append(dict(customer_id=f'CUST-{i:03d}',name=f'Demo Customer {i:02d}',email=f'customer{i:02d}@example.com',city=['Bengaluru','Chennai','Mumbai','Delhi','Hyderabad'][i%5]))
    statuses=['PLACED','CONFIRMED','PROCESSING','PACKED','SHIPPED','OUT_FOR_DELIVERY','DELIVERED']
    for i in range(1,251):
        c=customers[(i-1)%50]; p=R.choice(products); s=statuses[(i-1)%7]; qty=R.randint(1,3)
        age=R.randint(5,20) if s=='DELIVERED' else R.randint(0,3)
        placed=TODAY-timedelta(days=age); eta=placed+timedelta(days=5)
        orders.append(dict(order_id=f'ORD-{1000+i}',customer_id=c['customer_id'],product_id=p['product_id'],quantity=qty,unit_price=p['price'],total_amount=qty*p['price'],status=s,order_date=placed.isoformat(),expected_delivery=eta.isoformat(),tracking_number=f'TRK-{100000+i}' if s in statuses[4:] else '',ponr_reached=s in statuses[4:]))
    policies={
      'returns':'Eligible items may be returned within 7 days of delivery. Contact support for exceptions.',
      'refunds':'Approved refunds are initiated after return inspection; bank processing times vary.',
      'warranty':'Manufacturing defects are covered for the warranty period shown in the product catalogue; accidental damage is excluded.',
      'shipping':'Delivery estimates are available in order tracking; delays may occur.',
      'cancellation':'Cancellation is allowed before shipment, subject to order validation. After shipment, contact support for return options.',
      'order_changes':'Order changes before shipment are subject to validation and availability. Shipment is the demo point of no return.',
      'payments':'Never share card numbers, passwords or OTPs in chat. Duplicate charges should be escalated to support.',
      'privacy':'Only access orders and carts belonging to the authenticated customer. Demo records are fictional.',
      'escalation':'Send a complaint to the configured human support team when the customer requests human help, is highly frustrated, or reports a serious unresolved issue.',
      'damaged_items':'Contact support for damaged deliveries. Do not use an item that appears electrically unsafe.'}
    for name,body in policies.items(): (KB/'policies'/f'{name}.md').write_text(f'# {name.replace("_"," ").title()} policy\n\n{body}\n',encoding='utf-8')
    for name,rows in [('products.xlsx',products),('customers.xlsx',customers),('orders.xlsx',orders),('cart.xlsx',cart)]:
        write_xlsx(name,rows); print(f'{name}: {len(rows)} records')
    print('Product FAQ documents: 100; Q&A pairs: 1000; buying guides: 10; policies: 10')
    print('SUCCESS: Mock data generated.')

if __name__=='__main__': main()
