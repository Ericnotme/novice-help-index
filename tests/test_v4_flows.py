"""Offline shape, dating and corporate-action checks. No market rows in tests."""
import json
import unittest
from datetime import datetime
from decimal import Decimal

from experiments.v4_flows import CN, CODES, cleared, nav_history, net_flow


class FundFlowTests(unittest.TestCase):
    def setUp(self):
        self.day = "2026-08-03"
        self.data = [{"SEC_CODE":c, "STAT_DATE":self.day, "TOT_VOL":"123.45"} for c in CODES]

    def rows(self):
        return cleared(json.dumps({"result":self.data}), self.day)

    def test_shares_are_units_not_ten_thousands(self):
        self.assertEqual(self.rows()["518880"], 1234500)

    def test_wrong_day_duplicate_missing_rejected(self):
        self.data.append(self.data[-1])
        with self.assertRaises(ValueError):
            self.rows()
        self.data.pop()
        self.data[-1]["STAT_DATE"] = "2026-08-05"
        with self.assertRaises(ValueError):
            self.rows()
        self.data.pop()
        with self.assertRaises(ValueError):
            self.rows()

    @staticmethod
    def payload(code, day, marker=""):
        ts = int(datetime.fromisoformat(day).replace(tzinfo=CN).timestamp())*1000
        data = [dict(x=ts, y=1.1234, unitMoney=marker)]
        return f'var fS_code = "{code}"; var Data_netWorthTrend = {json.dumps(data)};'.encode()

    def test_midnight_and_units(self):
        raw = self.payload("518880",self.day)
        self.assertEqual(nav_history(raw,"518880",[self.day]), {self.day:Decimal("1.1234")})
        with self.assertRaises(ValueError):
            nav_history(raw,"513100",[self.day])
        with self.assertRaises(ValueError):
            nav_history(raw,"518880",[self.day,"2026-08-04"])

    def test_split_ex_dates_and_missing_do_not_count_as_inflows(self):
        for d in ("2026-07-02", "2026-07-03"):
            self.assertEqual(net_flow("512480",d,500,1000,Decimal("1.12")), (None,None))
        self.assertEqual(net_flow("513100",self.day,100,101,None),(None,None))
        self.assertEqual(net_flow("518880",self.day,100,120,Decimal("2.4")),
                         (Decimal("48"),Decimal("0.2")))
        with self.assertRaises(ValueError):
            net_flow("518880",self.day,100,200,Decimal("1.2"))

    def test_non_retroactive_overseas_nav_and_new_split(self):
        d = "2026-12-11"
        self.assertEqual(nav_history(self.payload("513100",d),"513100",[d]), {})
        with self.assertRaises(ValueError):
            nav_history(self.payload("518880",d,"拆分"), "518880", [d])
